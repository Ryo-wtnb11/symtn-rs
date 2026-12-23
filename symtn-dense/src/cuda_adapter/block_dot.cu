// symtn block dots: one launch reduces every block of a `DotTable`
// (symtn-dense/src/cuda_dot_table.rs documents the encoding) to per-tile
// sums of conj(lhs[lo + i]) * rhs[ro + i], which the host adds per block in
// tile order. A tile is TILE consecutive elements of one block, one
// 256-thread CTA per tile.
//
// Accumulation order (the contract `cuda_block_dots` documents): each term is
// the Host's `adjoint(l.widen()) * r.widen()` in f64, separate multiply and
// add (NVRTC compiles with --fmad=false); thread t adds its terms t, t + 256,
// ... of the tile in ascending order from zero; the 256 thread sums are
// combined by the fixed pairwise tree. Widening is per element, so a
// single-precision payload is never copied.
enum : int { TILE = 4096, PER_THREAD = TILE / THREADS, RHS_PIECES = 2 };

// sum += conj(l) * r, in f64. A real payload has no imaginary part to carry:
// its term never touches `im`, which stays +0, so an infinite real entry
// does not make a NaN imaginary part.
__device__ inline void add_term(Cx<double>& sum, float l, float r) { sum.re += (double)l * (double)r; }
__device__ inline void add_term(Cx<double>& sum, double l, double r) { sum.re += l * r; }
template <typename R> __device__ inline void add_term(Cx<double>& sum, Cx<R> l, Cx<R> r) {
  const double lr = l.re, li = l.im, rr = r.re, ri = r.im;
  sum.re += lr * rr + li * ri;
  sum.im += lr * ri - li * rr;
}

// Field order and types match `BlockDotArgs` in block_dot.rs (repr(C)).
// `rhs[p]` is rhs piece p (a job's second word); an unused slot repeats
// piece 0 and is never read. `scale` is read by the norm entries only.
template <typename T> struct Args { const T* lhs; const T* rhs[RHS_PIECES]; const i64* table; double* results; double scale; };

template <typename T> __device__ void block_dot_tile(const Args<T>& args) {
  __shared__ double sh[THREADS];
  __shared__ i64 job_sh;
  const i64* table = args.table;
  const i64 n_jobs = table[0];
  const i64* jobs = table + table[2];
  const i64* tprefix = table + table[3];
  const i64 tile = (i64)blockIdx.x;
  if (threadIdx.x == 0) job_sh = tile_job(tprefix, n_jobs, tile);
  __syncthreads();
  const i64 job = job_sh;
  const i64* word = jobs + 4 * job;
  const T* lhs = args.lhs + word[0];
  const T* rhs = args.rhs[word[1]] + word[2];
  const i64 len = word[3];
  const i64 first = (tile - tprefix[job]) * TILE;

  Cx<double> sum = {0.0, 0.0};
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) {
    const i64 e = first + threadIdx.x + k * THREADS;
    if (e < len) add_term(sum, lhs[e], rhs[e]);
  }
  const double re = tree(sh, sum.re, SumOp());
  const double im = tree(sh, sum.im, SumOp());
  if (threadIdx.x == 0) {
    args.results[2 * tile] = re;
    args.results[2 * tile + 1] = im;
  }
}

extern "C" __global__ void __launch_bounds__(256) symtn_block_dot_f32(Args<float> a) { block_dot_tile<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_dot_f64(Args<double> a) { block_dot_tile<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_dot_c32(Args<Cx<float>> a) { block_dot_tile<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_dot_c64(Args<Cx<double>> a) { block_dot_tile<Cx<double>>(a); }

// Norm entries: per tile of a job's `lhs` block, the sum of |x / scale|^2
// (|x|^2 when `scale` is 1) and the maximum of max(|re|, |im|), both in the
// payload's real lane R, written widened (exactly) to the tile's two words.
// The accumulation order is the dot's: thread t adds its terms t, t + 256,
// ... in ascending order from zero, the 256 thread values combined by the
// fixed pairwise tree, all in R. Components are divided before they are
// squared, as BLAS nrm2 scales.
template <typename T> struct NormLane;
template <> struct NormLane<float> { typedef float R; };
template <> struct NormLane<double> { typedef double R; };
template <> struct NormLane<Cx<float>> { typedef float R; };
template <> struct NormLane<Cx<double>> { typedef double R; };

__device__ inline float magnitude(float x) { return fabsf(x); }
__device__ inline double magnitude(double x) { return fabs(x); }

template <typename R> __device__ inline void add_norm_part(R& sum, R& peak, R x, R scale, bool scaled) {
  peak = nan_max(peak, magnitude(x));
  const R v = scaled ? x / scale : x;
  sum += v * v;
}
__device__ inline void add_norm(float& sum, float& peak, float x, float scale, bool scaled) {
  add_norm_part(sum, peak, x, scale, scaled);
}
__device__ inline void add_norm(double& sum, double& peak, double x, double scale, bool scaled) {
  add_norm_part(sum, peak, x, scale, scaled);
}
template <typename R> __device__ inline void add_norm(R& sum, R& peak, Cx<R> x, R scale, bool scaled) {
  add_norm_part(sum, peak, x.re, scale, scaled);
  add_norm_part(sum, peak, x.im, scale, scaled);
}

template <typename T> __device__ void block_norm_tile(const Args<T>& args) {
  typedef typename NormLane<T>::R R;
  __shared__ R sh[THREADS];
  __shared__ i64 job_sh;
  const i64* table = args.table;
  const i64 n_jobs = table[0];
  const i64* jobs = table + table[2];
  const i64* tprefix = table + table[3];
  const i64 tile = (i64)blockIdx.x;
  if (threadIdx.x == 0) job_sh = tile_job(tprefix, n_jobs, tile);
  __syncthreads();
  const i64 job = job_sh;
  const i64* word = jobs + 4 * job;
  const T* x = args.lhs + word[0];
  const i64 len = word[3];
  const i64 first = (tile - tprefix[job]) * TILE;
  const R scale = (R)args.scale;
  const bool scaled = args.scale != 1.0;

  R sum = 0, peak = 0;
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) {
    const i64 e = first + threadIdx.x + k * THREADS;
    if (e < len) add_norm(sum, peak, x[e], scale, scaled);
  }
  sum = tree(sh, sum, SumOp());
  peak = tree(sh, peak, MaxOp());
  if (threadIdx.x == 0) {
    args.results[2 * tile] = (double)sum;
    args.results[2 * tile + 1] = (double)peak;
  }
}

extern "C" __global__ void __launch_bounds__(256) symtn_block_norm_f32(Args<float> a) { block_norm_tile<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_norm_f64(Args<double> a) { block_norm_tile<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_norm_c32(Args<Cx<float>> a) { block_norm_tile<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_norm_c64(Args<Cx<double>> a) { block_norm_tile<Cx<double>>(a); }
