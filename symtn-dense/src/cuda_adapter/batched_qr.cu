// symtn kernel around cuBLAS's batched QR (geqrfBatched), which returns the
// reflectors H_j = I - tau_j v_j v_j^H of A = H_0 ... H_{k-1} R and no Q. Three
// passes, one 256-thread CTA per job and column, over the address arrays that
// the vendor calls take. `Table::launch_qr` (batched_blas.rs) checks the
// extents, and cuda_batched_qr (batched_qr.rs) states the algorithm:
//
//   Q = E - V X,  T^-1 X = V^H E,  V^H V = T^-1 + T^-H,
//
// with E the wanted columns of the identity and T the triangular factor of the
// reflectors, whose diagonal is tau. A reflector with tau_j = 0 is the
// identity: its column of V is zero and its row of T^-1 is that of the
// identity, so its row of X is zero.

// Field order and types match `QrArgs` in batched_blas.rs (repr(C)). Every
// pointer is an array with one address per job.
template <typename T> struct Args {
  const T* const* source; T* const* q; T* const* r;
  T* const* a; T* const* tau; int* const* exponents; T* const* inverse; T* const* solution;
  i64 m; i64 n; i64 q0; i64 q1; i64 transposed; i64 width;
};

template <typename T> __device__ inline bool is_zero(T x) { return re(x) == 0 && im(x) == 0; }

// p with |p| = 1 and conj(p) d = |d|; 1 for d = 0. The scale keeps the squares
// in range.
template <typename T> __device__ inline T unit_phase(T d) {
  typedef typename Lane<T>::R R;
  if (is_zero(d)) return make<T>(1, 0);
  if (im(d) == 0) return make<T>(re(d) < 0 ? (R)-1 : (R)1, 0);
  const T s = scale2(d, -exponent(amag(d)));
  const R norm = root(abs2(s));
  return make<T>(re(s) / norm, im(s) / norm);
}

// The compact m x n blocks, each column scaled by the power of two that brings
// its largest entry into [1, 2): that changes neither the reflectors nor the
// digits of R, and keeps every squared norm in range.
template <typename T> __device__ void load(const Args<T>& a) {
  typedef typename Lane<T>::R R;
  __shared__ R red[WARPS];
  const i64 job = blockIdx.x / a.width, c = blockIdx.x % a.width;
  const T* source = a.source[job] + (a.transposed ? c : c * a.m);
  const i64 step = a.transposed ? a.n : 1;
  T* column = a.a[job] + c * a.m;
  R largest = 0;
  for (i64 i = threadIdx.x; i < a.m; i += THREADS) largest = mx(largest, amag(source[i * step]));
  largest = block_max(largest, red);
  const int e = largest > 0 ? exponent(largest) : 0;
  for (i64 i = threadIdx.x; i < a.m; i += THREADS) column[i] = scale2(source[i * step], -e);
  if (threadIdx.x == 0) a.exponents[job][c] = e;
}

// From the reflectors and R in `a`: the output R in the Host gauge (diagonal
// real and non-negative) at its own scale, upper trapezoid only; E into the
// output Q, each column times the phase its row of R gave up; V^H E into the
// right-hand side of X; and -T^-H on the diagonal of `inverse`, to which
// V^H V is added.
template <typename T> __device__ void factors(const Args<T>& a) {
  const i64 job = blockIdx.x / a.width, c = blockIdx.x % a.width;
  const i64 m = a.m, n = a.n, k = m < n ? m : n, q = a.q1 - a.q0;
  const T* A = a.a[job];
  const T* tau = a.tau[job];
  const T zero = make<T>(0, 0), one = make<T>(1, 0);
  if (a.r != nullptr && c < n) {
    T* r = a.r[job];
    const int e = a.exponents[job][c];
    for (i64 i = threadIdx.x; i <= c && i < k; i += THREADS) {
      T x = mul(cj(unit_phase(A[i + i * m])), A[i + c * m]);
      if (i == c) x = make<T>(re(x), 0);
      r[a.transposed ? c + i * n : i + c * q] = scale2(x, e);
    }
  }
  if (c < k) {
    T* column = a.inverse[job] + c * k;
    for (i64 i = threadIdx.x; i < k; i += THREADS) {
      column[i] = i != c ? zero : is_zero(tau[c]) ? one : neg(cj(recip(tau[c])));
    }
  }
  if (c < q) {
    const i64 row = a.q0 + c;
    const T p = row < k ? unit_phase(A[row + row * m]) : one;
    T* out = a.q[job];
    for (i64 i = threadIdx.x; i < m; i += THREADS) {
      out[a.transposed ? c + i * q : i + c * m] = i == row ? p : zero;
    }
    T* column = a.solution[job] + c * k;
    for (i64 i = threadIdx.x; i < k; i += THREADS) {
      const T v = row < i || is_zero(tau[i]) ? zero : row == i ? one : A[row + i * m];
      column[i] = mul(cj(v), p);
    }
  }
}

// V over the reflectors: R and the implied unit diagonal made explicit.
template <typename T> __device__ void reflectors(const Args<T>& a) {
  const i64 job = blockIdx.x / a.width, c = blockIdx.x % a.width;
  const bool identity = is_zero(a.tau[job][c]);
  T* column = a.a[job] + c * a.m;
  for (i64 i = threadIdx.x; i < a.m; i += THREADS) {
    if (identity || i < c) column[i] = make<T>(0, 0);
    else if (i == c) column[i] = make<T>(1, 0);
  }
}

extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_load_f32(Args<float> a) { load<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_load_f64(Args<double> a) { load<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_load_c32(Args<Cx<float>> a) { load<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_load_c64(Args<Cx<double>> a) { load<Cx<double>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_factors_f32(Args<float> a) { factors<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_factors_f64(Args<double> a) { factors<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_factors_c32(Args<Cx<float>> a) { factors<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_factors_c64(Args<Cx<double>> a) { factors<Cx<double>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_reflectors_f32(Args<float> a) { reflectors<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_reflectors_f64(Args<double> a) { reflectors<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_reflectors_c32(Args<Cx<float>> a) { reflectors<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_batched_qr_reflectors_c64(Args<Cx<double>> a) { reflectors<Cx<double>>(a); }
