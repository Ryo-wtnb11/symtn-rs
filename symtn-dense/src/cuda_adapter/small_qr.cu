// symtn small compact QR: one 256-thread CTA per job of a small-factor table
// (symtn-dense/src/cuda_small_factor_table.rs documents the encoding), the
// job's whole m x n block in dynamic shared memory, no padding.
//
// The algorithm is LAPACK's geqr2 / ung2r (zlarfg's reflector, zlarf's
// update, ung2r's backward accumulation), the one the Host and cuSOLVER run,
// followed by the Host gauge (MatrixAlgebraKit `positive = true`): column j
// of Q and row j of R are scaled by the phase of R_jj, and nothing is scaled
// when R_jj = 0. zlarfg's R_jj is real, so that phase is its sign.
//
// Every reduction has a fixed shape (per-lane serial sums, a __shfl_xor
// butterfly, warps summed in order), there are no atomics, and NVRTC compiles
// with --fmad=false: a replay is bitwise identical whatever the grid order.
enum : int { HEADER = 4, JOB_WORDS = 8, THREADS = 256, WARPS = 8 };
enum : int { J_SRC = 0, J_M, J_N, J_A, J_B };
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

// 1/z (zladiv(1, z) without its range guard: the block is prescaled).
__device__ inline float  recip(float z)  { return 1.0f / z; }
__device__ inline double recip(double z) { return 1.0 / z; }
template <typename R> __device__ inline Cx<R> recip(Cx<R> z) {
  R d = z.re * z.re + z.im * z.im;
  return {z.re / d, -z.im / d};
}

__device__ inline float  shfl(float v, int m)  { return __shfl_xor_sync(0xffffffffu, v, m); }
__device__ inline double shfl(double v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
template <typename R> __device__ inline Cx<R> shfl(Cx<R> v, int m) { return {shfl(v.re, m), shfl(v.im, m)}; }

// Every lane ends with the same bits: a + b and b + a are equal in IEEE.
template <typename T> __device__ inline T warp_sum(T v) {
  for (int m = 16; m > 0; m >>= 1) v = add(v, shfl(v, m));
  return v;
}

// LAPACK's safe range for squared norms, sqrt(safmin/eps) and its inverse,
// rounded inward to powers of two: the block-wide scale keeps R and the
// trailing updates in range; each reflector scales its own column too.
__device__ inline float  small_bound(float)  { return 0x1p-51f; }
__device__ inline double small_bound(double) { return 0x1p-484; }
__device__ inline int big_exponent(float)  { return 51; }
__device__ inline int big_exponent(double) { return 484; }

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

// cc[r] -= v[r] * (s * Σ_{i >= j} conj(v[i]) cc[i]) over rows j..m-1, with
// v[j] = 1 implied: one warp applies I - s v v^H to one column.
template <typename T>
__device__ inline void reflect(const T* v, T* cc, int j, int m, T s, int lane) {
  const T one = make<T>(1, 0);
  T d = make<T>(0, 0);
  for (int i = j + lane; i < m; i += 32) d = add(d, mul(cj(i == j ? one : v[i]), cc[i]));
  const T f = mul(s, warp_sum(d));
  for (int i = j + lane; i < m; i += 32) cc[i] = sub(cc[i], mul(i == j ? one : v[i], f));
}

// Field order and types match `SmallFactorArgs` in small_factor.rs
// (repr(C), five u64).
template <typename T> struct Args {
  const T* src; T* left; T* right; T* middle; const i64* table;
};

template <typename T>
__device__ void small_qr(const Args<T>& a) {
  typedef typename Lane<T>::R R;
  extern __shared__ __align__(16) unsigned char smem[];
  R* red = (R*)smem;
  T* broadcast = (T*)(smem + BROADCAST);
  const i64* table = a.table;
  const i64 jobs = table[0];
  const i64 job = table[HEADER + JOB_WORDS * jobs + blockIdx.x];
  const i64* w = table + HEADER + JOB_WORDS * job;
  const int m = (int)w[J_M], n = (int)w[J_N], k = min(m, n);
  T* A = (T*)(smem + SCRATCH);
  T* tau = A + m * n;
  T* beta = tau + k;
  const T* src = a.src + w[J_SRC];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const T zero = make<T>(0, 0), one = make<T>(1, 0);

  // Load, and scale by 2^e (exact) when the largest entry lies outside the
  // safe range, so R and the trailing updates stay in range.
  R amax = 0;
  for (int i = t; i < m * n; i += THREADS) {
    T x = src[i];
    A[i] = x;
    amax = mx(amax, amag(x));
  }
  amax = block_max(amax, red);
  int e = 0;
  if (amax > 0 && amax < small_bound(amax)) e = -exponent(amax);
  else if (amax > 0 && exponent(amax) >= big_exponent(amax)) e = big_exponent(amax) - 1 - exponent(amax);
  if (e != 0) {
    for (int i = t; i < m * n; i += THREADS) A[i] = scale2(A[i], e);
    __syncthreads();
  }

  // geqr2: H_j = I - tau_j v v^H, v stored below the diagonal.
  //
  // Each reflector is formed on its column scaled by 2^-ec, ec the exponent
  // of the column's own largest entry (zlarfg's range protection, as an
  // exact power of two): the block-wide scale above bounds only the block's
  // largest entry, so a column of entries tiny next to an O(1) entry
  // elsewhere would otherwise underflow its squared norm. tau and v are
  // scale-free; beta is scaled back exactly.
  for (int j = 0; j < k; ++j) {
    T* col = A + j * m;
    R tail_max = 0;
    for (int i = j + 1 + t; i < m; i += THREADS) tail_max = mx(tail_max, amag(col[i]));
    tail_max = block_max(tail_max, red);
    const T alpha = col[j];
    const R col_max = mx(tail_max, amag(alpha));
    // H_j = I when the column below the diagonal is exactly zero and alpha
    // is real (zlarfg's tau = 0).
    const bool reflects = !(tail_max == 0 && im(alpha) == 0);
    const int ec = reflects ? exponent(col_max) : 0;
    R tail = 0;
    if (reflects) {
      for (int i = j + 1 + t; i < m; i += THREADS) tail += abs2(scale2(col[i], -ec));
      tail = block_sum(tail, red);
    }
    if (t == 0) {
      if (!reflects) {
        tau[j] = zero;
        beta[j] = alpha;
      } else {
        const T as = scale2(alpha, -ec);
        const R ar = re(as), ai = im(as);
        const R norm = root(ar * ar + ai * ai + tail);
        const R b = ar >= 0 ? -norm : norm;
        tau[j] = make<T>((b - ar) / b, -ai / b);
        beta[j] = make<T>(scale2(b, ec), 0);
        broadcast[0] = recip(sub(as, make<T>(b, 0)));
      }
    }
    __syncthreads();
    if (reflects) {
      const T tj = tau[j];
      const T s = broadcast[0];
      for (int i = j + 1 + t; i < m; i += THREADS) col[i] = mul(scale2(col[i], -ec), s);
      __syncthreads();
      // H_j^H on the trailing columns (zlarf with conj(tau)).
      for (int c = j + 1 + warp; c < n; c += WARPS) reflect(col, A + c * m, j, m, cj(tj), lane);
      __syncthreads();
    }
  }

  // R (k x n, ld k), gauged, unscaled: the upper trapezoid only; the zeroed
  // output keeps the rest.
  T* r_out = a.right + w[J_B];
  for (int c = warp; c < n; c += WARPS) {
    for (int j = lane; j <= min(c, k - 1); j += 32) {
      T x = j == c ? beta[j] : A[j + c * m];
      if (re(beta[j]) < 0) x = neg(x);
      r_out[j + c * k] = scale2(x, -e);
    }
  }
  __syncthreads();

  // ung2r: Q = H_0 ... H_{k-1} [I_k; 0], accumulated backward in place.
  for (int i = k - 1; i >= 0; --i) {
    T* col = A + i * m;
    const T ti = tau[i];
    if (re(ti) != 0 || im(ti) != 0) {
      for (int c = i + 1 + warp; c < k; c += WARPS) reflect(col, A + c * m, i, m, ti, lane);
      __syncthreads();
    }
    for (int r = t; r < m; r += THREADS) {
      col[r] = r < i ? zero : r == i ? sub(one, ti) : mul(neg(ti), col[r]);
    }
    __syncthreads();
  }

  // Q (m x k, ld m), gauged.
  T* q_out = a.left + w[J_A];
  for (int idx = t; idx < m * k; idx += THREADS) {
    T x = A[idx];
    q_out[idx] = re(beta[idx / m]) < 0 ? neg(x) : x;
  }
}

extern "C" __global__ void __launch_bounds__(256) symtn_small_qr_f32(Args<float> a) { small_qr<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_qr_f64(Args<double> a) { small_qr<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_qr_c32(Args<Cx<float>> a) { small_qr<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_qr_c64(Args<Cx<double>> a) { small_qr<Cx<double>>(a); }
