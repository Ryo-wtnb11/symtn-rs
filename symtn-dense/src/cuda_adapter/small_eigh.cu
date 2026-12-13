// symtn small Hermitian EIGH: one 256-thread CTA per job of a small-factor
// table (symtn-dense/src/cuda_small_factor_table.rs documents the encoding),
// the job's n x n block and its eigenvectors in dynamic shared memory.
//
// Two-sided cyclic Jacobi on the lower triangle (mirrored), the parallel
// round-robin ordering, Rutishauser's rotation made Hermitian by a phase
// (reviews/small-batched-factor/design.md §9.3). The block is scaled by an
// exact power of two so its largest entry lies in [1, 2); a pair rotates
// only above the absolute floor eps*|A|_F/n', which bounds every 2x2
// quantity, and the solve stops after the first sweep with no rotation, so
// |off(A)|_F <= eps*|A|_F. (No relative criterion: symtn claims no relative
// accuracy, and on graded spectra it kept rotating tiny entries for 60% more
// sweeps.) Then the eigenvalues are ranked ascending by total
// order (stable), each eigenvector gets the Host gauge (its first entry of
// largest widened |.|^2 real non-negative), and both are written in place.
//
// Fixed-shape reductions, no atomics, --fmad=false: a replay is bitwise
// identical whatever the grid order.
enum : int { FLAGS = 128, VERDICT = 160 };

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

template <typename T>
__device__ void small_eigh(const SmallArgs<T>& a) {
  typedef typename Lane<T>::R R;
  extern __shared__ __align__(16) unsigned char smem[];
  R* red = (R*)smem;
  int* flags = (int*)(smem + FLAGS);
  int* verdict = (int*)(smem + VERDICT);
  i64* table = a.table;
  const i64 jobs = table[0];
  const i64 max_sweeps = table[1];
  const i64 job = table[HEADER + JOB_WORDS * jobs + blockIdx.x];
  const i64* w = table + HEADER + JOB_WORDS * job;
  const int n = (int)w[J_N];
  // An empty block has nothing to solve; it returns before any barrier (n
  // is the same for every thread of the CTA), so its zero-trip step loop
  // never leaves the sweep flags' reset and read without the barrier
  // between them.
  if (n == 0) {
    if (threadIdx.x == 0) table[HEADER + (JOB_WORDS + 1) * jobs + job] = 0;
    return;
  }
  const int np = n + (n & 1), h = np / 2;
  // design.md §9.6: payload A, V, s*e; real lambda, c, a_pp', a_qq'; i32
  // rank, rotate. CudaSmallFactorOp::Eigh.footprint is this layout.
  // A's leading dimension is odd, so a row (stride la) falls in distinct
  // shared-memory banks: the row phase is conflict-free for every payload.
  const int la = n | 1;
  T* A = (T*)(smem + SCRATCH);
  T* V = A + la * n;
  T* SE = V + n * n;
  R* lam = (R*)(SE + h);
  R* C = lam + n;
  R* DP = C + h;
  R* DQ = DP + h;
  int* rank = (int*)(DQ + h);
  int* rot = rank + n;
  const T* src = a.src + w[J_SRC];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const T zero = make<T>(0, 0), one = make<T>(1, 0);

  // Load the lower triangle, mirrored, the diagonal's imaginary part
  // dropped; V = I.
  R amax = 0;
  for (int idx = t; idx < n * n; idx += THREADS) {
    const int i = idx % n, j = idx / n;
    V[idx] = i == j ? one : zero;
    if (i < j) continue;
    T x = src[idx];
    if (i == j) x = make<T>(re(x), 0);
    A[i + j * la] = x;
    if (i != j) A[j + i * la] = cj(x);
    amax = mx(amax, amag(x));
  }
  amax = block_max(amax, red);
  // Scale so the largest entry lies in [1, 2): exact, undone on lambda.
  const int e = amax > 0 ? -exponent(amax) : 0;
  R fro2 = 0;
  for (int idx = t; idx < n * n; idx += THREADS) {
    T* a_ij = A + idx % n + (idx / n) * la;
    const T x = scale2(*a_ij, e);
    *a_ij = x;
    fro2 += abs2(x);
  }
  fro2 = block_sum(fro2, red);
  const R eps = lane_eps(amax);
  const R floor2 = eps * eps * fro2 / ((R)np * (R)np);

  int sweeps = 0, status = 0;
  for (;;) {
    if (sweeps == max_sweeps) { status = 1; break; }
    ++sweeps;
    if (lane == 0) flags[warp] = 0;
    for (int k = 0; k < np - 1; ++k) {
      // (i) the step's rotations, from A at the step start: one thread per
      // pair.
      int rotated = 0;
      for (int j = t; j < h; j += THREADS) {
        int p, q;
        pair_of(k, j, np, &p, &q);
        int r = 0;
        if (q < n) {
          const R alpha = re(A[p + p * la]), beta = re(A[q + q * la]);
          const T g = A[p + q * la];
          const R g2 = abs2(g);
          if (g2 > floor2) {
            const R ag = root(g2);
            const R zeta = (beta - alpha) / (2 * ag);
            const R az = amag(zeta);
            const R tt = az > zeta_big(amax) ? 1 / (2 * zeta)
                                              : (zeta >= 0 ? (R)1 : (R)-1) / (az + root(1 + zeta * zeta));
            const R c = 1 / root(1 + tt * tt);
            SE[j] = scal(scal(g, 1 / ag), tt * c);
            C[j] = c;
            DP[j] = alpha - tt * ag;
            DQ[j] = beta + tt * ag;
            r = 1;
          }
        }
        rot[j] = r;
        rotated |= r;
      }
      if (__any_sync(0xffffffffu, rotated) && lane == 0) flags[warp] = 1;
      __syncthreads();
      // (ii) columns of A and V: col_p <- c col_p - conj(se) col_q,
      // col_q <- se col_p + c col_q.
      for (int j = warp; j < h; j += WARPS) {
        if (!rot[j]) continue;
        int p, q;
        pair_of(k, j, np, &p, &q);
        const R c = C[j];
        const T se = SE[j], sec = cj(se);
        for (int m = 0; m < 2; ++m) {
          T* M = m == 0 ? A : V;
          const int ld = m == 0 ? la : n;
          for (int i = lane; i < n; i += 32) {
            const T xp = M[i + p * ld], xq = M[i + q * ld];
            M[i + p * ld] = sub(scal(xp, c), mul(sec, xq));
            M[i + q * ld] = add(mul(se, xp), scal(xq, c));
          }
        }
      }
      __syncthreads();
      // (iii) rows of A: row_p <- c row_p - se row_q, row_q <- conj(se)
      // row_p + c row_q; then Rutishauser's exact 2x2 block.
      for (int j = warp; j < h; j += WARPS) {
        if (!rot[j]) continue;
        int p, q;
        pair_of(k, j, np, &p, &q);
        const R c = C[j];
        const T se = SE[j], sec = cj(se);
        for (int col = lane; col < n; col += 32) {
          const T xp = A[p + col * la], xq = A[q + col * la];
          A[p + col * la] = sub(scal(xp, c), mul(se, xq));
          A[q + col * la] = add(mul(sec, xp), scal(xq, c));
        }
        __syncwarp();
        if (lane == 0) {
          A[p + p * la] = make<T>(DP[j], 0);
          A[q + q * la] = make<T>(DQ[j], 0);
          A[p + q * la] = zero;
          A[q + p * la] = zero;
        }
      }
      __syncthreads();
    }
    // Any rotation in this sweep? The barrier after the read keeps the
    // next sweep's reset from racing it.
    int any = 0;
    for (int v = 0; v < WARPS; ++v) any |= flags[v];
    __syncthreads();
    if (!any) break;
  }

  // Eigenvalues, unscaled (rounded only in the subnormal range).
  R bad = 0;
  for (int j = t; j < n; j += THREADS) {
    const R l = scale2(re(A[j + j * la]), -e);
    lam[j] = l;
    if (!finite(l)) bad = 1;
  }
  bad = block_max(bad, red);
  // A cap reached is the solve's failure and is reported first.
  if (bad != 0 && status == 0) status = 2;
  // Stable ascending rank by total order.
  for (int j = t; j < n; j += THREADS) {
    const long long kj = total_key(lam[j]);
    int r = 0;
    for (int i = 0; i < n; ++i) {
      const long long ki = total_key(lam[i]);
      r += ki < kj || (ki == kj && i < j);
    }
    rank[j] = r;
  }
  __syncthreads();

  // The Host gauge per column, one warp per column, written to its rank.
  T* v_out = a.left + w[J_A];
  T* d_out = a.middle + w[J_D];
  const i64 d_stride = w[J_D_STRIDE];
  for (int j = warp; j < n; j += WARPS) {
    const T* col = V + j * n;
    double best = 0.0;
    int best_row = n;
    for (int i = lane; i < n; i += 32) {
      const Cx<double> x = widen(col[i]);
      const double ns = x.re * x.re + x.im * x.im;
      if (best < ns) { best = ns; best_row = i; }
    }
    for (int m = 16; m > 0; m >>= 1) {
      const double ob = __shfl_xor_sync(0xffffffffu, best, m);
      const int orow = __shfl_xor_sync(0xffffffffu, best_row, m);
      if (beats(ob, orow, best, best_row)) { best = ob; best_row = orow; }
    }
    // unit_phase: none for a zero column or a pivot already real
    // non-negative.
    bool phase = false;
    T scale = one;
    if (best != 0.0) {
      const Cx<double> x = widen(col[best_row]);
      if (!(x.im == 0.0 && x.re >= 0.0)) {
        const double norm = __dsqrt_rn(best);
        scale = cj(narrow<T>(Cx<double>{x.re / norm, x.im / norm}));
        phase = true;
      }
    }
    T* out = v_out + (i64)rank[j] * n;
    for (int i = lane; i < n; i += 32) out[i] = phase ? mul(col[i], scale) : col[i];
    if (lane == 0) d_out[(i64)rank[j] * d_stride] = make<T>(lam[j], 0);
  }
  if (t == 0) table[HEADER + (JOB_WORDS + 1) * jobs + job] = (i64)status | ((i64)sweeps << 8);
}

extern "C" __global__ void __launch_bounds__(256) symtn_small_eigh_f32(SmallArgs<float> a) { small_eigh<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_eigh_f64(SmallArgs<double> a) { small_eigh<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_eigh_c32(SmallArgs<Cx<float>> a) { small_eigh<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_eigh_c64(SmallArgs<Cx<double>> a) { small_eigh<Cx<double>>(a); }
