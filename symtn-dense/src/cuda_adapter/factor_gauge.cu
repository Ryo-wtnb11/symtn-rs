// symtn column gauge (FactorGauge::LargestInLeft): one CTA per column `j` of
// member `b` of a compact column-major left factor makes the column's first
// largest-|.|^2 entry real non-negative, and scales row `j` of the matching
// right factor by the same phase. Every operation is the one the Host
// (symtn-dense/src/factor_gauge.rs, gauge_left_column and the second sweep)
// performs in num_complex, in its order; NVRTC compiles with --fmad=false and
// no fast math, so the results are the Host's bits.
typedef long long i64;
template <typename R> struct Cx { R re, im; };

// The Host widens every lane to Complex64 before it compares.
__device__ inline Cx<double> widen(float x)  { return {(double)x, 0.0}; }
__device__ inline Cx<double> widen(double x) { return {x, 0.0}; }
__device__ inline Cx<double> widen(Cx<float> x) { return {(double)x.re, (double)x.im}; }
__device__ inline Cx<double> widen(Cx<double> x) { return x; }

// GaugeScalar::narrow: `value.re as f32` (round to nearest) and friends.
template <typename T> __device__ inline T narrow(Cx<double> v);
template <> __device__ inline float narrow<float>(Cx<double> v) { return (float)v.re; }
template <> __device__ inline double narrow<double>(Cx<double> v) { return v.re; }
template <> __device__ inline Cx<float> narrow<Cx<float>>(Cx<double> v) { return {(float)v.re, (float)v.im}; }
template <> __device__ inline Cx<double> narrow<Cx<double>>(Cx<double> v) { return v; }

__device__ inline float  cj(float x)  { return x; }
__device__ inline double cj(double x) { return x; }
template <typename R> __device__ inline Cx<R> cj(Cx<R> x) { return {x.re, -x.im}; }

// num_complex's `Mul`.
__device__ inline float  mul(float a, float b)   { return a * b; }
__device__ inline double mul(double a, double b) { return a * b; }
template <typename R> __device__ inline Cx<R> mul(Cx<R> a, Cx<R> b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

// `multiplier != T::NO_PHASE` (IEEE: -0 equals 0, NaN differs).
__device__ inline bool nonzero(float x)  { return x != 0.0f; }
__device__ inline bool nonzero(double x) { return x != 0.0; }
template <typename R> __device__ inline bool nonzero(Cx<R> x) { return !(x.re == (R)0 && x.im == (R)0); }

// Field order and types match `GaugeArgs<D>` in factor_gauge.rs (repr(C)).
template <typename T> struct Args {
  T* left; T* right;
  i64 rows; i64 k; i64 left_member_stride;
  i64 cols; i64 right_member_stride;
};

// "b beats a" in the order whose maximum is the Host's sequential
// `best_norm_sqr < norm_sqr` winner: larger key, then lower row. Only rows
// with a key above 0 (so neither zero nor NaN) are ever candidates, so the
// order is total on them and the tree's shape cannot change the winner.
__device__ inline bool beats(double bn, i64 br, double an, i64 ar) {
  return bn > an || (bn == an && br < ar);
}

template <typename T>
__device__ void gauge(const Args<T>& a) {
  __shared__ double key[256];
  __shared__ i64 row[256];
  __shared__ T phase;
  __shared__ int has_phase;
  const i64 j = (i64)blockIdx.x % a.k;
  const i64 b = (i64)blockIdx.x / a.k;
  T* col = a.left + b * a.left_member_stride + j * a.rows;
  const int t = threadIdx.x;
  // This thread's rows in increasing order: the first strictly larger key
  // wins, as in the Host's scan.
  double best = 0.0;
  i64 best_row = a.rows;
  for (i64 i = t; i < a.rows; i += 256) {
    Cx<double> v = widen(col[i]);
    double ns = v.re * v.re + v.im * v.im;
    if (best < ns) { best = ns; best_row = i; }
  }
  key[t] = best; row[t] = best_row;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s && beats(key[t + s], row[t + s], key[t], row[t])) {
      key[t] = key[t + s]; row[t] = row[t + s];
    }
    __syncthreads();
  }
  // unit_phase: none for a zero column or a pivot already real non-negative.
  if (t == 0) {
    double ns = key[0];
    int some = 0;
    if (ns != 0.0) {
      Cx<double> v = widen(col[row[0]]);
      if (!(v.im == 0.0 && v.re >= 0.0)) {
        double norm = __dsqrt_rn(ns);  // IEEE, as f64::sqrt
        phase = narrow<T>(Cx<double>{v.re / norm, v.im / norm});
        some = 1;
      }
    }
    has_phase = some;
  }
  __syncthreads();
  if (!has_phase) return;
  const T p = phase;
  const T left_scale = cj(p);
  for (i64 i = t; i < a.rows; i += 256) col[i] = mul(col[i], left_scale);
  if (a.right == nullptr || !nonzero(p)) return;
  T* r = a.right + b * a.right_member_stride + j;
  for (i64 c = t; c < a.cols; c += 256) r[c * a.k] = mul(r[c * a.k], p);
}

extern "C" __global__ void __launch_bounds__(256) symtn_gauge_f32(Args<float> a) { gauge<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_gauge_f64(Args<double> a) { gauge<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_gauge_c32(Args<Cx<float>> a) { gauge<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_gauge_c64(Args<Cx<double>> a) { gauge<Cx<double>>(a); }
