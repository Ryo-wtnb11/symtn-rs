// Device helpers the small-factor kernels share (small_qr.cu, small_eigh.cu,
// small_svd.cu):
// the table encoding, payload-generic arithmetic and fixed-shape CTA
// reductions. Prepended after factor_common.cuh with
// `concat!(include_str!(..))`.
enum : int { HEADER = 4, JOB_WORDS = 8, THREADS = 256, WARPS = 8 };
// Header word of a launch's form: a QR's transposed + 2 * columns
// (`CudaQrForm::header_word`), an EIGH's EIGH_VALUES or 0, an SVD's SVD_*. The
// values forms accumulate no vectors: they write the values with stride 1 and
// the status, in the real lane, after them.
enum : int { FORM = 3, QR_COMPACT = 0, QR_FULL, QR_NULL };
enum : int { EIGH_VALUES = 1, SVD_FULL = 1, SVD_VALUES };
enum : int { J_SRC = 0, J_M, J_N, J_A, J_B, J_D, J_D_STRIDE };
// SMALL_FACTOR_SCRATCH_BYTES in cuda_small_factor_table.rs: the reduction
// partials at 0, the broadcast scalar at 128, the matrix after.
enum : int { SCRATCH = 256, BROADCAST = 128 };

template <typename T> struct Lane;
template <> struct Lane<float> { typedef float R; };
template <> struct Lane<double> { typedef double R; };
template <> struct Lane<Cx<float>> { typedef float R; };
template <> struct Lane<Cx<double>> { typedef double R; };

template <typename T> __device__ inline T make(typename Lane<T>::R re, typename Lane<T>::R im);
template <> __device__ inline float make<float>(float re, float) { return re; }
template <> __device__ inline double make<double>(double re, double) { return re; }
template <> __device__ inline Cx<float> make<Cx<float>>(float re, float im) { return {re, im}; }
template <> __device__ inline Cx<double> make<Cx<double>>(double re, double im) { return {re, im}; }

__device__ inline float  re(float x)  { return x; }
__device__ inline double re(double x) { return x; }
template <typename R> __device__ inline R re(Cx<R> x) { return x.re; }
__device__ inline float  im(float)  { return 0.0f; }
__device__ inline double im(double) { return 0.0; }
template <typename R> __device__ inline R im(Cx<R> x) { return x.im; }

__device__ inline float  add(float a, float b)   { return a + b; }
__device__ inline double add(double a, double b) { return a + b; }
template <typename R> __device__ inline Cx<R> add(Cx<R> a, Cx<R> b) { return {a.re + b.re, a.im + b.im}; }
__device__ inline float  sub(float a, float b)   { return a - b; }
__device__ inline double sub(double a, double b) { return a - b; }
template <typename R> __device__ inline Cx<R> sub(Cx<R> a, Cx<R> b) { return {a.re - b.re, a.im - b.im}; }
__device__ inline float  neg(float a)  { return -a; }
__device__ inline double neg(double a) { return -a; }
template <typename R> __device__ inline Cx<R> neg(Cx<R> a) { return {-a.re, -a.im}; }

__device__ inline float  abs2(float x)  { return x * x; }
__device__ inline double abs2(double x) { return x * x; }
template <typename R> __device__ inline R abs2(Cx<R> x) { return x.re * x.re + x.im * x.im; }
__device__ inline float  mx(float a, float b)   { return fmaxf(a, b); }
__device__ inline double mx(double a, double b) { return fmax(a, b); }
__device__ inline float  root(float x)  { return sqrtf(x); }
__device__ inline double root(double x) { return sqrt(x); }
// The larger component's magnitude: within sqrt(2) of |x|, enough to choose
// a power-of-two scale.
__device__ inline float  amag(float x)  { return fabsf(x); }
__device__ inline double amag(double x) { return fabs(x); }
template <typename R> __device__ inline R amag(Cx<R> x) { return mx(amag(x.re), amag(x.im)); }

__device__ inline float  scale2(float x, int e)  { return ldexpf(x, e); }
__device__ inline double scale2(double x, int e) { return ldexp(x, e); }
template <typename R> __device__ inline Cx<R> scale2(Cx<R> x, int e) { return {scale2(x.re, e), scale2(x.im, e)}; }

__device__ inline int exponent(float x)  { return ilogbf(x); }
__device__ inline int exponent(double x) { return ilogb(x); }

__device__ inline float  shfl(float v, int m)  { return __shfl_xor_sync(0xffffffffu, v, m); }
__device__ inline double shfl(double v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
template <typename R> __device__ inline Cx<R> shfl(Cx<R> v, int m) { return {shfl(v.re, m), shfl(v.im, m)}; }

// 1/z (zladiv(1, z) without its range guard: the callers prescale).
__device__ inline float  recip(float z)  { return 1.0f / z; }
__device__ inline double recip(double z) { return 1.0 / z; }
template <typename R> __device__ inline Cx<R> recip(Cx<R> z) {
  R d = z.re * z.re + z.im * z.im;
  return {z.re / d, -z.im / d};
}

// Every lane ends with the same bits: a + b and b + a are equal in IEEE.
template <typename T> __device__ inline T warp_sum(T v) {
  for (int m = 16; m > 0; m >>= 1) v = add(v, shfl(v, m));
  return v;
}

// The CTA's sum (or maximum) of one value per thread, the same bits in every
// thread; `red` is the 8-word partial scratch, free again on return.
template <typename R> __device__ R block_sum(R v, R* red) {
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  R s = red[0];
  for (int w = 1; w < WARPS; ++w) s += red[w];
  __syncthreads();
  return s;
}
template <typename R> __device__ R block_max(R v, R* red) {
  for (int m = 16; m > 0; m >>= 1) v = mx(v, shfl(v, m));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  R s = red[0];
  for (int w = 1; w < WARPS; ++w) s = mx(s, red[w]);
  __syncthreads();
  return s;
}

// The Jacobi kernels' shared pieces (small_eigh.cu, small_svd.cu): the lane
// epsilon, the 2x2 rotation's large-zeta branch, real scaling, the total
// order of a real lane, and the round-robin pair schedule.
__device__ inline float  lane_eps(float)  { return 0x1p-23f; }
__device__ inline double lane_eps(double) { return 0x1p-52; }
// Beyond this |zeta|, 1 + zeta^2 rounds to zeta^2 and t = 1/(2 zeta).
__device__ inline float  zeta_big(float)  { return 0x1p12f; }
__device__ inline double zeta_big(double) { return 0x1p26; }

template <typename R> __device__ inline Cx<R> scal(Cx<R> x, R c) { return {x.re * c, x.im * c}; }
__device__ inline float  scal(float x, float c)    { return x * c; }
__device__ inline double scal(double x, double c)  { return x * c; }

// f64::total_cmp's key: the bits, the magnitude bits flipped for negatives.
__device__ inline long long total_key(double x) {
  long long k = __double_as_longlong(x);
  return k ^ ((k >> 63) & 0x7fffffffffffffffLL);
}
__device__ inline long long total_key(float x) {
  int k = __float_as_int(x);
  return (long long)(k ^ ((k >> 31) & 0x7fffffff));
}

__device__ inline bool finite(float x)  { return isfinite(x); }
__device__ inline bool finite(double x) { return isfinite(x); }

// Pair `j` of step `k` of the round-robin on n' indices: (k, n'-1) for
// j = 0, ((k+j) mod (n'-1), (k-j) mod (n'-1)) otherwise, ordered p < q.
__device__ inline void pair_of(int k, int j, int np, int* p, int* q) {
  const int m = np - 1;
  int a, b;
  if (j == 0) { a = k; b = m; }
  else { a = (k + j) % m; b = (k - j + m) % m; }
  *p = a < b ? a : b;
  *q = a < b ? b : a;
}

// Field order and types match `SmallFactorArgs` in small_factor.rs
// (repr(C), five u64); `middle`, the spectrum, is in the real lane. The
// kernels that report a status write it into the table's status section.
template <typename T> struct SmallArgs {
  const T* src; T* left; T* right; typename Lane<T>::R* middle; i64* table;
};
