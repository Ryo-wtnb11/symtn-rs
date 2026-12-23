// symtn block dots and block norms: one launch reduces every block of a
// `DotTable` (symtn-dense/src/cuda_dot_table.rs documents the encoding) to
// two words per tile, which the host combines per block in tile order. A tile
// is TILE consecutive elements of one block, one 256-thread CTA per tile.
//
// Accumulation order (the contract `cuda_block_dots` documents), all in the
// payload's real lane R: separate multiply and add (NVRTC compiles with
// --fmad=false); thread t adds its terms t, t + 256, ... of the tile in
// ascending order from zero; the 256 thread values are combined by the fixed
// pairwise tree. The tile's two words are written widened (exactly).
enum : int { TILE = 4096, PER_THREAD = TILE / THREADS, RHS_PIECES = 2 };

// Field order and types match `BlockDotArgs` in block_dot.rs (repr(C)).
// `rhs[p]` is rhs piece p (a job's second word); an unused slot repeats
// piece 0 and is never read. `scale` is read by the norm entries only.
template <typename T> struct Args { const T* lhs; const T* rhs[RHS_PIECES]; const i64* table; double* results; double scale; };

// The dot entries: the real and imaginary parts of the sum of
// conj(l[e]) * r[e]. A real payload has no imaginary part to carry: its term
// never touches `im`, which stays +0, so an infinite real entry does not make
// a NaN imaginary part.
template <typename R> __device__ inline void add_dot(R& re, R&, R l, R r) { re += l * r; }
template <typename R> __device__ inline void add_dot(R& re, R& im, Cx<R> l, Cx<R> r) {
  re += l.re * r.re + l.im * r.im;
  im += l.re * r.im - l.im * r.re;
}
struct DotTerm {
  typedef SumOp Second;
  template <typename R, typename T> __device__ void operator()(R& re, R& im, const T* l, const T* r) const {
    add_dot(re, im, *l, *r);
  }
};

// The norm entries: the sum of |x / scale|^2 (|x|^2 when `scale` is 1) and
// the maximum of max(|re|, |im|). Components are divided before they are
// squared, as BLAS nrm2 scales.
__device__ inline float magnitude(float x) { return fabsf(x); }
__device__ inline double magnitude(double x) { return fabs(x); }
template <typename R> struct NormTerm {
  typedef MaxOp Second;
  R scale;
  bool scaled;
  __device__ void part(R& sum, R& peak, R x) const {
    peak = nan_max(peak, magnitude(x));
    const R v = scaled ? x / scale : x;
    sum += v * v;
  }
  __device__ void operator()(R& sum, R& peak, const R* x, const R*) const { part(sum, peak, *x); }
  __device__ void operator()(R& sum, R& peak, const Cx<R>* x, const Cx<R>*) const {
    part(sum, peak, x->re);
    part(sum, peak, x->im);
  }
};

// One tile: `term(first, second, lhs + e, rhs + e)` over its elements, the
// thread values combined by SumOp and by Term::Second.
template <typename T, typename Term> __device__ void block_tile(const Args<T>& args, Term term) {
  typedef typename Lane<T>::R R;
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
  const T* lhs = args.lhs + word[0];
  const T* rhs = args.rhs[word[1]] + word[2];
  const i64 len = word[3];
  const i64 first_element = (tile - tprefix[job]) * TILE;

  R first = 0, second = 0;
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) {
    const i64 e = first_element + threadIdx.x + k * THREADS;
    if (e < len) term(first, second, lhs + e, rhs + e);
  }
  first = tree(sh, first, SumOp());
  second = tree(sh, second, typename Term::Second());
  if (threadIdx.x == 0) {
    args.results[2 * tile] = (double)first;
    args.results[2 * tile + 1] = (double)second;
  }
}

template <typename T> __device__ void block_dot_tile(const Args<T>& args) { block_tile(args, DotTerm()); }
template <typename T> __device__ void block_norm_tile(const Args<T>& args) {
  typedef typename Lane<T>::R R;
  const NormTerm<R> term = {(R)args.scale, args.scale != 1.0};
  block_tile(args, term);
}

extern "C" __global__ void __launch_bounds__(256) symtn_block_dot_f32(Args<float> a) { block_dot_tile<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_dot_f64(Args<double> a) { block_dot_tile<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_dot_c32(Args<Cx<float>> a) { block_dot_tile<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_dot_c64(Args<Cx<double>> a) { block_dot_tile<Cx<double>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_norm_f32(Args<float> a) { block_norm_tile<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_norm_f64(Args<double> a) { block_norm_tile<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_norm_c32(Args<Cx<float>> a) { block_norm_tile<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_block_norm_c64(Args<Cx<double>> a) { block_norm_tile<Cx<double>>(a); }
