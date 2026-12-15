// symtn Hermitian admission: one launch reduces every (member, region) of a
// `HermitianTable` (symtn-dense/src/cuda_hermitian.rs documents the encoding)
// to per-tile statistics, which the host combines and decides with the rule.
// Each region `(offset, n)` is a column-major n x n block (lda = n), cut into
// tiles of TILE consecutive elements, one 256-thread CTA per tile.
//
// Why each tile normalizes by its own maximum: the residual normalizer needs
// the input maximum, and across the tiles of one region that dependency
// would need a second launch. Inside a CTA the three stages are three passes
// over values held in registers; the host rescales the tiles by exact powers
// of two. The scale and the subtraction stay in the payload's lane, as on the
// Host; the sums of squares accumulate the widened lane values in f64.
enum : int { TILE = 1024, PER_THREAD = TILE / THREADS, RESULT_WORDS = 6 };

template <typename T> struct Lane;
template <> struct Lane<float> { typedef float R; enum : int { MAX_EXP = 128 }; };
template <> struct Lane<double> { typedef double R; enum : int { MAX_EXP = 1024 }; };
template <> struct Lane<Cx<float>> { typedef float R; enum : int { MAX_EXP = 128 }; };
template <> struct Lane<Cx<double>> { typedef double R; enum : int { MAX_EXP = 1024 }; };

// |x| in the lane: the complex modulus by hypot, so a modulus past the lane's
// range is infinite and rejects.
__device__ inline double mag(float x) { return (double)fabsf(x); }
__device__ inline double mag(double x) { return fabs(x); }
__device__ inline double mag(Cx<float> x) { return (double)hypotf(x.re, x.im); }
__device__ inline double mag(Cx<double> x) { return hypot(x.re, x.im); }

// |x|^2 of the widened value: re^2 + im^2 of a normalized value is below
// 16, so it cannot overflow.
__device__ inline double sq(float x) { double v = x; return v * v; }
__device__ inline double sq(double x) { return x * x; }
template <typename R> __device__ inline double sq(Cx<R> x) {
  double re = x.re, im = x.im;
  return re * re + im * im;
}

__device__ inline float scl(float x, float s) { return x * s; }
__device__ inline double scl(double x, double s) { return x * s; }
template <typename R> __device__ inline Cx<R> scl(Cx<R> x, R s) { return {x.re * s, x.im * s}; }

// a - conj(b), in the lane.
__device__ inline float anti(float a, float b) { return a - b; }
__device__ inline double anti(double a, double b) { return a - b; }
template <typename R> __device__ inline Cx<R> anti(Cx<R> a, Cx<R> b) { return {a.re - b.re, a.im + b.im}; }

// `power_of_two_normalizer` in cuda_hermitian.rs, for a finite positive
// `scale`: 2^-k, k = floor(log2(scale)) from the exponent bits, clamped to
// [-(max_exp - 2), max_exp - 2]; 1 when `scale` is zero or non-finite.
__device__ inline double normalizer(double scale, int max_exp) {
  if (!(scale > 0.0) || scale - scale != 0.0) return 1.0;
  const i64 bits = __double_as_longlong(scale);
  const int biased = (int)((bits >> 52) & 0x7ff);
  int floor_log2;
  if (biased == 0) {
    const i64 mantissa = bits & ((1LL << 52) - 1);
    floor_log2 = 63 - __clzll(mantissa) - 1074;
  } else {
    floor_log2 = biased - 1023;
  }
  const int k = min(max(floor_log2, -(max_exp - 2)), max_exp - 2);
  return __longlong_as_double((i64)(1023 - k) << 52);
}

// Field order and types match `HermitianArgs` in hermitian.rs (repr(C)).
template <typename T> struct Args { const T* src; const i64* table; double* results; };

template <typename T> __device__ void hermitian_tile(const Args<T>& args) {
  typedef typename Lane<T>::R R;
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
  const i64 offset = jobs[2 * job], n = jobs[2 * job + 1];
  const i64 first = (tile - tprefix[job]) * TILE, count = n * n;
  const T* src = args.src + offset;

  // Pass 1: the tile's elements `a` and their transposed partners `b`, and
  // the maximum magnitude of both (so the subtraction below stays in range).
  T a[PER_THREAD], b[PER_THREAD];
  double m = 0.0;
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) {
    const i64 e = first + threadIdx.x + k * THREADS;
    a[k] = T{};
    b[k] = T{};
    if (e < count) {
      const i64 i = e % n, j = e / n;
      a[k] = src[e];
      b[k] = src[j + i * n];
      m = nan_max(m, nan_max(mag(a[k]), mag(b[k])));
    }
  }
  m = tree(sh, m, MaxOp());
  const double s = normalizer(m, Lane<T>::MAX_EXP);
  const R sl = (R)s;

  // Pass 2: the normalized input's sum of squares and the residual
  // d = a·s − conj(b·s), kept in place of `a`, with its maximum magnitude.
  double ss = 0.0, rho = 0.0;
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) {
    const T as = scl(a[k], sl);
    ss += sq(as);
    a[k] = anti(as, scl(b[k], sl));
    rho = nan_max(rho, mag(a[k]));
  }
  ss = tree(sh, ss, SumOp());
  rho = tree(sh, rho, MaxOp());
  const double r = normalizer(rho, Lane<T>::MAX_EXP);
  const R rl = (R)r;

  // Pass 3: the normalized residual's sum of squares.
  double rss = 0.0;
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) rss += sq(scl(a[k], rl));
  rss = tree(sh, rss, SumOp());

  if (threadIdx.x == 0) {
    double* out = args.results + tile * RESULT_WORDS;
    out[0] = m;
    out[1] = s;
    out[2] = ss;
    out[3] = rho;
    out[4] = r;
    out[5] = rss;
  }
}

extern "C" __global__ void __launch_bounds__(256) symtn_hermitian_f32(Args<float> a) { hermitian_tile<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_hermitian_f64(Args<double> a) { hermitian_tile<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_hermitian_c32(Args<Cx<float>> a) { hermitian_tile<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_hermitian_c64(Args<Cx<double>> a) { hermitian_tile<Cx<double>>(a); }
