// The eigenvectors of a general eigendecomposition in the Host's form, and the
// check of each eigenpair. One thread block per output column: it reads the
// solver's vector (of a real matrix: one column, or the real and the imaginary
// column of a complex pair), scales it to unit 2-norm, turns its first entry of
// largest modulus real and non-negative, writes it with its eigenvalue, and
// then forms |A v - d v| from what it wrote. Everything runs in double, on
// values divided by the largest component of the vector and of the matrix, so
// no payload's square leaves the range. The helpers are in factor_common.cuh.

template <typename T> struct Lane { typedef T R; };
template <typename Q> struct Lane<Cx<Q>> { typedef Q R; };

// Ten words, in the order of `Columns::push` in cusolver.rs.
template <typename T> struct Column {
  typedef Cx<typename Lane<T>::R> E;
  const T* a; const T* re; const T* im;
  E* v; E* d;
  i64 n;
  double sign, value_re, value_im, bound;
};
template <typename T> struct Args { const Column<T>* columns; int* flags; };

// What a flag says; `cuda_eig_vectors` in eig.rs reads them.
enum { ACCEPTED = 0, NO_VECTOR = 1, LARGE_RESIDUAL = 2 };

// Every thread's value in one, their sum or their largest.
__device__ double fold(double* cells, double own, bool sum) {
  cells[threadIdx.x] = own;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int t = 1; t < 256; ++t) {
      if (sum) cells[0] += cells[t];
      else if (cells[t] > cells[0]) cells[0] = cells[t];
    }
  }
  __syncthreads();
  const double all = cells[0];
  __syncthreads();
  return all;
}

// The larger component; infinite if one is not finite.
__device__ inline double largest(Cx<double> x) {
  const double re = fabs(x.re), im = fabs(x.im);
  const double finite = 1.7976931348623157e308;
  if (!(re <= finite && im <= finite)) return __longlong_as_double(0x7ff0000000000000LL);
  return re > im ? re : im;
}

template <typename T>
__device__ inline Cx<double> solved(const Column<T>& c, i64 i) {
  Cx<double> x = widen(c.re[i]);
  if (c.im != nullptr) x.im = c.sign * widen(c.im[i]).re;
  return x;
}

template <typename T>
__device__ void finish(const Args<T>& args) {
  typedef typename Column<T>::E E;
  __shared__ double cells[256];
  const Column<T> c = args.columns[blockIdx.x];
  int* flag = args.flags + blockIdx.x;
  const int t = threadIdx.x;
  const i64 n = c.n;

  double top = 0.0;
  for (i64 i = t; i < n; i += 256) {
    const double x = largest(solved(c, i));
    if (x > top) top = x;
  }
  top = fold(cells, top, false);
  if (!(top > 0.0 && top <= 1.7976931348623157e308)) {
    if (t == 0) *flag = NO_VECTOR;
    return;
  }

  double sum = 0.0, best = 0.0;
  i64 row = n;
  for (i64 i = t; i < n; i += 256) {
    const Cx<double> x = solved(c, i);
    const Cx<double> w = {x.re / top, x.im / top};
    const double square = w.re * w.re + w.im * w.im;
    sum += square;
    if (best < square) { best = square; row = i; }
  }
  const double norm = __dsqrt_rn(fold(cells, sum, true));
  const double pivot = fold(cells, best, false);
  // The first row of those with the largest square.
  row = -(i64)fold(cells, best == pivot ? -(double)row : -(double)n, false);
  const Cx<double> p = solved(c, row);
  const double modulus = __dsqrt_rn(pivot);
  const Cx<double> phase = {p.re / top / modulus, -(p.im / top) / modulus};
  for (i64 i = t; i < n; i += 256) {
    const Cx<double> x = solved(c, i);
    Cx<double> w = mul(Cx<double>{x.re / top, x.im / top}, phase);
    if (i == row) w = {modulus, 0.0};
    c.v[i] = narrow<E>(Cx<double>{w.re / norm, w.im / norm});
  }
  const Cx<double> value = {c.value_re, c.value_im};
  if (t == 0) *c.d = narrow<E>(value);

  double scale = 0.0;
  for (i64 k = 0; k < n; ++k) {
    for (i64 i = t; i < n; i += 256) {
      const double x = largest(widen(c.a[i + k * n]));
      if (x > scale) scale = x;
    }
  }
  scale = fold(cells, scale, false);
  if (scale == 0.0) scale = 1.0;
  const Cx<double> shift = {-(value.re / scale), -(value.im / scale)};
  double residual = 0.0, frobenius = 0.0;
  for (i64 i = t; i < n; i += 256) {
    Cx<double> r = mul(shift, widen(c.v[i]));
    for (i64 k = 0; k < n; ++k) {
      Cx<double> a = widen(c.a[i + k * n]);
      a = {a.re / scale, a.im / scale};
      const Cx<double> x = mul(a, widen(c.v[k]));
      r = {r.re + x.re, r.im + x.im};
      frobenius += a.re * a.re + a.im * a.im;
    }
    residual += r.re * r.re + r.im * r.im;
  }
  residual = fold(cells, residual, true);
  frobenius = fold(cells, frobenius, true);
  // A residual that is not a number is not accepted either.
  if (t == 0) *flag = residual <= c.bound * c.bound * frobenius ? ACCEPTED : LARGE_RESIDUAL;
}

extern "C" __global__ void __launch_bounds__(256) symtn_eig_vectors_f32(Args<float> a) { finish<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_eig_vectors_f64(Args<double> a) { finish<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_eig_vectors_c32(Args<Cx<float>> a) { finish<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_eig_vectors_c64(Args<Cx<double>> a) { finish<Cx<double>>(a); }
