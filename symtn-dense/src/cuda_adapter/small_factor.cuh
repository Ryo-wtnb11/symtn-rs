// Device helpers the small-factor kernels share (small_qr.cu, small_eigh.cu):
// the table encoding, payload-generic arithmetic and fixed-shape CTA
// reductions. Prepended after factor_common.cuh with
// `concat!(include_str!(..))`.
enum : int { HEADER = 4, JOB_WORDS = 8, THREADS = 256, WARPS = 8 };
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

// Field order and types match `SmallFactorArgs` in small_factor.rs
// (repr(C), five u64). The kernels that report a status write it into the
// table's status section.
template <typename T> struct SmallArgs {
  const T* src; T* left; T* right; T* middle; i64* table;
};
