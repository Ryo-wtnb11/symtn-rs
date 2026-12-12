// Device helpers the symtn factorization kernels share (the column gauge
// and the small-factor kernels): the Host's arithmetic in num_complex's
// order, so every kernel applies one copy of the gauge rule. Prepended to
// each kernel source with `concat!(include_str!(..))`; NVRTC compiles with
// --fmad=false and no fast math.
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

// "b beats a" in the order whose maximum is the Host's sequential
// `best_norm_sqr < norm_sqr` winner: larger key, then lower row. Only rows
// with a key above 0 (so neither zero nor NaN) are ever candidates, so the
// order is total on them and the tree's shape cannot change the winner.
__device__ inline bool beats(double bn, i64 br, double an, i64 ar) {
  return bn > an || (bn == an && br < ar);
}

