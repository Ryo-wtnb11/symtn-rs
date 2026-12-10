// symtn grouped GEMM: one launch computes every job of a `CudaGemmTableHost`
// (symtn-dense/src/cuda_gemm_table.rs documents the encoding), each job cut
// into 32x32 output tiles, one 256-thread block per tile and member.
// C = alpha*coef_job * op(A) op(B) + beta*C per job, column-major, with
// op in {N, T, C} per operand for the whole launch.
//
// Every output element is owned by one thread, which sums its k terms in
// ascending k order with explicit fma: no split-k and no atomics, so a replay
// of the same table on the same device and build is bitwise reproducible.
// Compiled by NVRTC with --fmad=false and no fast math, as the move kernel.
typedef long long i64;
template <typename R> struct Cx { R re, im; };

__device__ inline float  scl(float x, float c)   { return x * c; }
__device__ inline double scl(double x, double c) { return x * c; }
template <typename R> __device__ inline Cx<R> scl(Cx<R> x, R c) { return {x.re * c, x.im * c}; }

__device__ inline float  mul(float a, float b)   { return a * b; }
__device__ inline double mul(double a, double b) { return a * b; }
template <typename R> __device__ inline Cx<R> mul(Cx<R> a, Cx<R> b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

__device__ inline float  add(float a, float b)   { return a + b; }
__device__ inline double add(double a, double b) { return a + b; }
template <typename R> __device__ inline Cx<R> add(Cx<R> a, Cx<R> b) { return {a.re + b.re, a.im + b.im}; }

// acc + a*b, each real product-sum one fused multiply-add.
__device__ inline float  fmac(float a, float b, float acc)    { return fmaf(a, b, acc); }
__device__ inline double fmac(double a, double b, double acc) { return fma(a, b, acc); }
template <typename R> __device__ inline Cx<R> fmac(Cx<R> a, Cx<R> b, Cx<R> acc) {
  R re = fmac(a.re, b.re, acc.re);
  re = fmac(-a.im, b.im, re);
  R im = fmac(a.re, b.im, acc.im);
  im = fmac(a.im, b.re, im);
  return {re, im};
}

__device__ inline float  cj(float x)  { return x; }
__device__ inline double cj(double x) { return x; }
template <typename R> __device__ inline Cx<R> cj(Cx<R> x) { return {x.re, -x.im}; }

__device__ inline bool is_one(float x)  { return x == 1.0f; }
__device__ inline bool is_one(double x) { return x == 1.0; }
template <typename R> __device__ inline bool is_one(Cx<R> x) { return x.re == (R)1 && x.im == (R)0; }

// The coefficient is stored as the bit pattern of the payload's real lane.
template <typename R> __device__ inline R coef_of(i64 bits);
template <> __device__ inline float coef_of<float>(i64 bits) {
  return __int_as_float((int)(bits & 0xffffffffLL));
}
template <> __device__ inline double coef_of<double>(i64 bits) {
  return __longlong_as_double(bits);
}

// HEADER_WORDS, JOB_WORDS and the flags in cuda_gemm_table.rs.
enum : int { HEADER = 4, JOB_WORDS = 12 };
enum : int { J_A = 0, J_B, J_C, J_M, J_N, J_K, J_LDA, J_LDB, J_LDC, J_COEF, J_FLAGS, J_ROW_TILES };
enum : int { F_COEF_UNIT = 1, F_K_ZERO = 2 };
enum : int { OP_A_TRANS = 1, OP_A_CONJ = 2, OP_B_TRANS = 4, OP_B_CONJ = 8 };
enum : int { BETA_OVERWRITE = 0, BETA_ACCUMULATE = 1, BETA_SCALE = 2 };
// TILE_SIDE in cuda_gemm_table.rs; KT is the k panel staged per step.
enum : int { TS = 32, KT = 16, THREADS = 256 };

// Field order and types match `GemmArgs<D>` in grouped_gemm.rs (repr(C)).
template <typename T> struct Args {
  const T* a; const T* b; T* c; const i64* table;
  i64 members; i64 stride_a; i64 stride_b; i64 stride_c;
  T alpha; T beta;
  int beta_mode; int alpha_zero;
};

template <typename T> __device__ inline void put(const Args<T>& a, T* d, T y) {
  if (a.beta_mode == BETA_OVERWRITE) *d = y;
  else if (a.beta_mode == BETA_ACCUMULATE) *d = add(*d, y);
  else *d = add(mul(a.beta, *d), y);
}

// beta*C with no product: zeros under overwrite (C is never read), nothing
// under accumulate.
template <typename T> __device__ inline void put_zero(const Args<T>& a, T* d) {
  if (a.beta_mode == BETA_OVERWRITE) *d = T{};
  else if (a.beta_mode == BETA_SCALE) *d = mul(a.beta, *d);
}

template <typename T, typename R>
__device__ void gemm_tile(const Args<T>& a) {
  __shared__ T as[TS][KT + 1];
  __shared__ T bs[KT][TS + 1];
  __shared__ int job_index;
  const i64* h = a.table;
  const i64 n_jobs = h[0];
  const int ops = (int)h[2];
  const i64* jobs = h + HEADER;
  const i64* tprefix = jobs + JOB_WORDS * n_jobs;
  // This block's job: the last one whose first tile is at or before it.
  if (threadIdx.x == 0) {
    i64 lo = 0, hi = n_jobs - 1, t = (i64)blockIdx.x;
    while (lo < hi) { i64 mid = (lo + hi + 1) / 2; if (tprefix[mid] <= t) lo = mid; else hi = mid - 1; }
    job_index = (int)lo;
  }
  __syncthreads();
  const i64* jb = jobs + JOB_WORDS * (i64)job_index;
  const i64 local = (i64)blockIdx.x - tprefix[job_index];
  const i64 m = jb[J_M], n = jb[J_N], k = jb[J_K];
  const i64 lda = jb[J_LDA], ldb = jb[J_LDB], ldc = jb[J_LDC];
  const i64 row_tiles = jb[J_ROW_TILES];
  const i64 i0 = (local % row_tiles) * TS, j0 = (local / row_tiles) * TS;
  const int flags = (int)jb[J_FLAGS];
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
  // The Host's job scale: alpha when the coefficient is one, else
  // alpha.scale_by_coefficient(coef), componentwise in the real lane.
  T al = a.alpha;
  if (!(flags & F_COEF_UNIT)) al = scl(al, coef_of<R>(jb[J_COEF]));
  const bool unit = is_one(al);
  // Block-uniform: no operand is read, so no barrier is reached either.
  const bool no_product = a.alpha_zero || (flags & F_K_ZERO);
  const bool a_trans = (ops & OP_A_TRANS) != 0, a_conj = (ops & OP_A_CONJ) != 0;
  const bool b_trans = (ops & OP_B_TRANS) != 0, b_conj = (ops & OP_B_CONJ) != 0;
  const i64 gi = i0 + tx;
  for (i64 member = blockIdx.y; member < a.members; member += gridDim.y) {
    T* c = a.c + jb[J_C] + member * a.stride_c;
    if (no_product) {
      for (int e = 0; e < 4; ++e) {
        i64 gj = j0 + ty + 8 * e;
        if (gi < m && gj < n) put_zero(a, c + gi + gj * ldc);
      }
      continue;
    }
    const T* A = a.a + jb[J_A] + member * a.stride_a;
    const T* B = a.b + jb[J_B] + member * a.stride_b;
    T acc[4] = {T{}, T{}, T{}, T{}};
    for (i64 k0 = 0; k0 < k; k0 += KT) {
      // Only the panel's real k steps are summed, so no padded 0*0 term
      // changes the sign of an exact zero.
      const int steps = (int)(k - k0 < KT ? k - k0 : KT);
      // op(A)[i0 + r, k0 + q] into as[r][q], reading along the stored fast
      // axis: rows for N, k for T/C.
      for (int l = threadIdx.x; l < TS * KT; l += THREADS) {
        int r, q;
        if (a_trans) { q = l % KT; r = l / KT; } else { r = l % TS; q = l / TS; }
        T x{};
        if (i0 + r < m && q < steps) {
          i64 gk = k0 + q;
          x = a_trans ? A[gk + (i0 + r) * lda] : A[(i0 + r) + gk * lda];
          if (a_conj) x = cj(x);
        }
        as[r][q] = x;
      }
      // op(B)[k0 + q, j0 + s] into bs[q][s]: k fast for N, columns for T/C.
      for (int l = threadIdx.x; l < KT * TS; l += THREADS) {
        int q, s;
        if (b_trans) { s = l % TS; q = l / TS; } else { q = l % KT; s = l / KT; }
        T x{};
        if (j0 + s < n && q < steps) {
          i64 gk = k0 + q;
          x = b_trans ? B[(j0 + s) + gk * ldb] : B[gk + (j0 + s) * ldb];
          if (b_conj) x = cj(x);
        }
        bs[q][s] = x;
      }
      __syncthreads();
      for (int q = 0; q < steps; ++q) {
        T x = as[tx][q];
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = fmac(x, bs[q][ty + 8 * e], acc[e]);
      }
      __syncthreads();
    }
    for (int e = 0; e < 4; ++e) {
      i64 gj = j0 + ty + 8 * e;
      if (gi < m && gj < n) put(a, c + gi + gj * ldc, unit ? acc[e] : mul(al, acc[e]));
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) symtn_gemm_f32(Args<float> a) { gemm_tile<float, float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_gemm_f64(Args<double> a) { gemm_tile<double, double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_gemm_c32(Args<Cx<float>> a) { gemm_tile<Cx<float>, float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_gemm_c64(Args<Cx<double>> a) { gemm_tile<Cx<double>, double>(a); }
