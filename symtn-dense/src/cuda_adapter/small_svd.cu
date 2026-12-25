// symtn small SVD (compact, or with square U and Vh): one 256-thread CTA per
// job of a small-factor table (symtn-dense/src/cuda_small_factor_table.rs
// documents the encoding), the job's block on its shorter side and the right
// rotations in dynamic shared memory.
//
// One-sided (Hestenes) Jacobi:
// W = A (m >= n) or A^H (m < n), L x k with k = min(m, n), scaled by an exact
// power of two so its largest entry lies in [1, 2). Pairs of columns follow
// the parallel round-robin ordering; a pair rotates when both columns lie
// above the null floor phi = eps*|W|_F and their cosine exceeds
// tol = (ceil(L/32) + 16)*eps, the resolution of the computed cosine. The
// test is relative because U is W with normalized columns: an absolute
// floor on the Gram entries cannot bound U's orthogonality for small
// singular values. A column at or below the floor is never rotated; its
// direction is completed orthonormally at the end (classical Gram-Schmidt
// from the unit vector of the row the accepted columns weigh least, a
// second pass only when the first keeps under half its norm),
// which moves the reconstruction by at most 2*sqrt(k)*eps*|A|_F. The floor
// sits at the rounding a rotation leaves in a column it collapses. Not
// lower (eps*|W|_F/k', say): the noise columns of a rank-deficient block
// would lie above it, and orthogonalizing them to the relative test costs
// about 1.7x the sweeps of a full-rank block. The solve stops
// after the first sweep with no rotation, or at the table's sweep cap.
// Then the singular values (each column's norm, with its own exact
// power-of-two scale) are ranked descending by total order (stable), every
// column of U gets the Host gauge (its first entry of largest widened |.|^2
// real non-negative) and the matching row of Vh the inverse phase, and all
// three are written in place.
//
// A full form appends L - k columns to W. They are null from the start, so
// the completion above makes W square, and they keep the phase it gives them.
// The values form takes the same rotations of W, whose columns' norms are all
// it needs, so its singular values are the other forms' bits.
//
// Fixed-shape reductions, no atomics, --fmad=false: a replay is bitwise
// identical whatever the grid order.

// Scratch after the 8 reduction partials at 0: the least-weight search's
// per-warp weights and rows, the sweep flags, the chosen row and its weight.
enum : int { WEIGHTS = 64, FLAGS = 128, ROWS = 160, PICK = 192, PICK_WEIGHT = 200 };

// The row `row` with weight `weight` comes before (`a_weight`, `a_row`):
// the smaller weight, then the lower row.
template <typename R>
__device__ inline bool lighter(R weight, int row, R a_weight, int a_row) {
  return weight < a_weight || (weight == a_weight && row < a_row);
}

template <typename T>
__device__ void small_svd(const SmallArgs<T>& a) {
  typedef typename Lane<T>::R R;
  extern __shared__ __align__(16) unsigned char smem[];
  R* red = (R*)smem;
  R* weights = (R*)(smem + WEIGHTS);
  int* flags = (int*)(smem + FLAGS);
  int* rows = (int*)(smem + ROWS);
  int* pick = (int*)(smem + PICK);
  R* pick_weight = (R*)(smem + PICK_WEIGHT);
  i64* table = a.table;
  const i64 jobs = table[0];
  const i64 max_sweeps = table[1];
  const i64 job = table[HEADER + JOB_WORDS * jobs + blockIdx.x];
  const i64* w = table + HEADER + JOB_WORDS * job;
  i64* status_word = table + HEADER + (JOB_WORDS + 1) * jobs + job;
  const int m = (int)w[J_M], n = (int)w[J_N];
  const int k = m < n ? m : n;
  // An empty block has nothing to solve; it returns before any barrier (k
  // is the same for every thread of the CTA).
  if (k == 0) {
    if (threadIdx.x == 0) *status_word = 0;
    return;
  }
  const bool wide = m < n;
  const int L = wide ? n : m;
  const bool vectors = table[FORM] != SVD_VALUES;
  // The columns of W: k, or with a full form L, those past k null.
  const int wc = table[FORM] == SVD_FULL ? L : k;
  // Scratch layout: payload W (leading dimension L rounded up to odd, so the
  // wide case's transposed load is conflict-free), V, P; real sigma; i32
  // rank, nulls; V, P and nulls only with vectors. CudaSmallFactorOp::Svd's
  // footprint is this layout.
  const int ld = L | 1;
  const int kp = k + (k & 1), h = kp / 2;
  T* W = (T*)(smem + SCRATCH);
  T* V = W + ld * wc;
  T* P = V + (vectors ? k * k : 0);
  R* sigma = (R*)(P + (vectors ? wc : 0));
  int* rank = (int*)(sigma + k);
  int* nulls = rank + k;
  const T* src = a.src + w[J_SRC];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const T zero = make<T>(0, 0), one = make<T>(1, 0);

  // Load W = A or A^H, read in A's own order; V = I.
  R amax = 0;
  for (int idx = t; idx < m * n; idx += THREADS) {
    const int i = idx % m, j = idx / m;
    const T x = src[idx];
    if (wide) W[j + i * ld] = cj(x);
    else W[i + j * ld] = x;
    amax = mx(amax, amag(x));
  }
  for (int idx = t; vectors && idx < k * k; idx += THREADS) V[idx] = idx % k == idx / k ? one : zero;
  amax = block_max(amax, red);
  // Scale so the largest entry lies in [1, 2): exact, undone on sigma.
  const int e = amax > 0 ? -exponent(amax) : 0;
  R fro2 = 0;
  for (int idx = t; idx < L * k; idx += THREADS) {
    T* x = W + idx % L + (idx / L) * ld;
    *x = scale2(*x, e);
    fro2 += abs2(*x);
  }
  fro2 = block_sum(fro2, red);
  const R eps = lane_eps(amax);
  const R floor2 = eps * eps * fro2;
  const R tol = ((R)((L + 31) / 32) + (R)16) * eps;

  int sweeps = 0, status = 0;
  for (;;) {
    if (sweeps == max_sweeps) { status = 1; break; }
    ++sweeps;
    int rotated = 0;
    for (int step = 0; step < kp - 1; ++step) {
      // One warp per pair: the three sums in one pass over the rows, the
      // rotation from the butterfly's bits (the same in every lane), then
      // the pair's columns of W and V. Pairs are disjoint, so a warp touches
      // only its own columns until the step's barrier.
      for (int j = warp; j < h; j += WARPS) {
        int p, q;
        pair_of(step, j, kp, &p, &q);
        if (q >= k) continue;
        T* wp = W + p * ld;
        T* wq = W + q * ld;
        R alpha = 0, beta = 0;
        T gamma = zero;
        for (int i = lane; i < L; i += 32) {
          const T xp = wp[i], xq = wq[i];
          alpha += abs2(xp);
          beta += abs2(xq);
          gamma = add(gamma, mul(cj(xp), xq));
        }
        alpha = warp_sum(alpha);
        beta = warp_sum(beta);
        gamma = warp_sum(gamma);
        // A null column is never rotated.
        if (!(alpha > floor2 && beta > floor2)) continue;
        const R ra = root(alpha), rb = root(beta);
        const T xi = scal(gamma, 1 / (ra * rb));
        const R axi = root(abs2(xi));
        if (!(axi > tol)) continue;
        const R ag = axi * ra * rb;
        const R zeta = (beta - alpha) / (2 * ag);
        const R az = amag(zeta);
        const R tt = az > zeta_big(amax) ? 1 / (2 * zeta)
                                          : (zeta >= 0 ? (R)1 : (R)-1) / (az + root(1 + zeta * zeta));
        const R c = 1 / root(1 + tt * tt);
        const T se = scal(scal(xi, 1 / axi), tt * c), sec = cj(se);
        // col_p <- c col_p - conj(se) col_q, col_q <- se col_p + c col_q.
        for (int i = lane; i < L; i += 32) {
          const T xp = wp[i], xq = wq[i];
          wp[i] = sub(scal(xp, c), mul(sec, xq));
          wq[i] = add(mul(se, xp), scal(xq, c));
        }
        T* vp = V + p * k;
        T* vq = V + q * k;
        for (int i = lane; vectors && i < k; i += 32) {
          const T xp = vp[i], xq = vq[i];
          vp[i] = sub(scal(xp, c), mul(sec, xq));
          vq[i] = add(mul(se, xp), scal(xq, c));
        }
        rotated = 1;
      }
      __syncthreads();
    }
    // Any rotation in this sweep? The barrier after the read keeps the next
    // sweep's writes from racing it.
    if (lane == 0) flags[warp] = rotated;
    __syncthreads();
    int any = 0;
    for (int v = 0; v < WARPS; ++v) any |= flags[v];
    __syncthreads();
    if (!any) break;
  }

  // Per column: null by the sweeps' own sum (the same bits), sigma by the
  // column's own exact scale, and a non-null column normalized in place.
  for (int j = warp; j < k; j += WARPS) {
    T* col = W + j * ld;
    R sum = 0, cmax = 0;
    for (int i = lane; i < L; i += 32) {
      sum += abs2(col[i]);
      cmax = mx(cmax, amag(col[i]));
    }
    sum = warp_sum(sum);
    for (int s = 16; s > 0; s >>= 1) cmax = mx(cmax, shfl(cmax, s));
    const bool is_null = !(sum > floor2);
    R scaled_sum = 0, nrm = 0;
    int c = 0;
    if (cmax > 0) {
      c = exponent(cmax);
      for (int i = lane; i < L; i += 32) scaled_sum += abs2(scale2(col[i], -c));
      nrm = root(warp_sum(scaled_sum));
    }
    if (vectors && !is_null) {
      const R inv = 1 / nrm;
      for (int i = lane; i < L; i += 32) col[i] = scal(scale2(col[i], -c), inv);
    }
    if (lane == 0) {
      // A zero column has no exponent; its singular value is 0.
      sigma[j] = cmax > 0 ? scale2(nrm, c - e) : (R)0;
      if (vectors) nulls[j] = is_null;
    }
  }
  for (int j = k + t; vectors && j < wc; j += THREADS) nulls[j] = 1;
  __syncthreads();
  // Stable descending rank by total order (sigma >= +0).
  for (int j = t; j < k; j += THREADS) {
    const long long kj = total_key(sigma[j]);
    int r = 0;
    for (int i = 0; i < k; ++i) {
      const long long ki = total_key(sigma[i]);
      r += ki > kj || (ki == kj && i < j);
    }
    rank[j] = r;
  }
  __syncthreads();
  R* d_out = a.middle + w[J_D];
  const i64 d_stride = w[J_D_STRIDE];
  if (!vectors) {
    for (int j = t; j < k; j += THREADS) d_out[(i64)rank[j] * d_stride] = sigma[j];
    if (t == 0) {
      d_out[k] = (R)status;
      *status_word = (i64)status | ((i64)sweeps << 8);
    }
    return;
  }

  // Complete the null columns in increasing order. The accepted columns
  // are the non-null ones and the null ones already completed. P holds the
  // second pass's coefficients (the phases are formed only afterwards). The
  // row weights rho_i = sum over accepted columns of |u[i]|^2 are kept in
  // the last null column, free until its own completion, which reads them
  // before it writes there; each completion adds its |x_i|^2.
  int last = -1;
  for (int j = 0; j < wc; ++j)
    if (nulls[j]) last = j;
  R* rho = last >= 0 ? (R*)(W + last * ld) : nullptr;
  if (last >= 0) {
    for (int i = t; i < L; i += THREADS) {
      R weight = 0;
      for (int acc = 0; acc < wc; ++acc)
        if (!nulls[acc]) weight += abs2(W[i + acc * ld]);
      rho[i] = weight;
    }
    __syncthreads();
  }
  for (int j = 0; j < wc; ++j) {
    if (!nulls[j]) continue;
    // The row the accepted columns weigh least, the first on ties: its unit
    // vector has the largest residual, 1 - rho >= (L - r)/L.
    R best = 0;
    int best_row = L;
    for (int i = t; i < L; i += THREADS) {
      const R weight = rho[i];
      if (best_row == L || lighter(weight, i, best, best_row)) { best = weight; best_row = i; }
    }
    for (int s = 16; s > 0; s >>= 1) {
      const R ob = shfl(best, s);
      const int orow = __shfl_xor_sync(0xffffffffu, best_row, s);
      if (orow < L && (best_row == L || lighter(ob, orow, best, best_row))) { best = ob; best_row = orow; }
    }
    if (lane == 0) { weights[warp] = best; rows[warp] = best_row; }
    __syncthreads();
    if (t == 0) {
      R pw = weights[0];
      int pr = rows[0];
      for (int v = 1; v < WARPS; ++v)
        if (rows[v] < L && (pr == L || lighter(weights[v], rows[v], pw, pr))) { pw = weights[v]; pr = rows[v]; }
      *pick = pr;
      *pick_weight = pw;
    }
    __syncthreads();
    const int row = *pick;
    // Twice is enough (Parlett-Kahan): when the first pass keeps at least
    // half of e_row's squared norm (1 - rho >= 1/2), its loss of
    // orthogonality is O(eps), and a second pass changes nothing that
    // matters; below that it runs.
    const bool second = *pick_weight > (R)0.5;
    T* x = W + j * ld;
    // First pass: x = e_row - sum_acc conj(u_acc[row]) u_acc.
    for (int i = t; i < L; i += THREADS) {
      T xi = i == row ? one : zero;
      for (int acc = 0; acc < wc; ++acc) {
        if (nulls[acc] && acc >= j) continue;
        xi = sub(xi, mul(cj(W[row + acc * ld]), W[i + acc * ld]));
      }
      x[i] = xi;
    }
    __syncthreads();
    R norm2 = 0;
    if (second) {
      // Second pass: x -= sum_acc (u_acc^H x) u_acc.
      for (int acc = warp; acc < wc; acc += WARPS) {
        if (nulls[acc] && acc >= j) continue;
        T d = zero;
        for (int i = lane; i < L; i += 32) d = add(d, mul(cj(W[i + acc * ld]), x[i]));
        d = warp_sum(d);
        if (lane == 0) P[acc] = d;
      }
      __syncthreads();
      for (int i = t; i < L; i += THREADS) {
        T xi = x[i];
        for (int acc = 0; acc < wc; ++acc) {
          if (nulls[acc] && acc >= j) continue;
          xi = sub(xi, mul(P[acc], W[i + acc * ld]));
        }
        x[i] = xi;
        norm2 += abs2(xi);
      }
    } else {
      for (int i = t; i < L; i += THREADS) norm2 += abs2(x[i]);
    }
    const R inv = 1 / root(block_sum(norm2, red));
    for (int i = t; i < L; i += THREADS) {
      const T xi = scal(x[i], inv);
      x[i] = xi;
      if (j != last) rho[i] += abs2(xi);
    }
    __syncthreads();
  }

  // The Host gauge per column of U (W's columns when tall, V's when wide),
  // one warp per column, written to its rank; its phase kept for Vh (zero:
  // none, as the Host's NO_PHASE). Columns past k stay as completed.
  T* u_out = a.left + w[J_A];
  T* vh_out = a.right + w[J_B];
  const T* U = wide ? V : W;
  const int lu = wide ? k : ld;
  const int uc = wide ? k : wc, vr = wide ? wc : k;
  for (int j = warp; j < uc; j += WARPS) {
    const T* col = U + j * lu;
    if (j >= k) {
      T* out = u_out + (i64)j * m;
      for (int i = lane; i < m; i += 32) out[i] = col[i];
      continue;
    }
    double best = 0.0;
    int best_row = m;
    for (int i = lane; i < m; i += 32) {
      const Cx<double> x = widen(col[i]);
      const double ns = x.re * x.re + x.im * x.im;
      if (best < ns) { best = ns; best_row = i; }
    }
    for (int s = 16; s > 0; s >>= 1) {
      const double ob = __shfl_xor_sync(0xffffffffu, best, s);
      const int orow = __shfl_xor_sync(0xffffffffu, best_row, s);
      if (beats(ob, orow, best, best_row)) { best = ob; best_row = orow; }
    }
    // unit_phase: none for a zero column or a pivot already real
    // non-negative.
    T phase = zero;
    if (best != 0.0) {
      const Cx<double> x = widen(col[best_row]);
      if (!(x.im == 0.0 && x.re >= 0.0)) {
        const double norm = __dsqrt_rn(best);
        phase = narrow<T>(Cx<double>{x.re / norm, x.im / norm});
      }
    }
    const bool scaled = !(re(phase) == (R)0 && im(phase) == (R)0);
    const T scale = cj(phase);
    T* out = u_out + (i64)rank[j] * m;
    for (int i = lane; i < m; i += 32) out[i] = scaled ? mul(col[i], scale) : col[i];
    if (lane == 0) {
      P[j] = phase;
      d_out[(i64)rank[j] * d_stride] = sigma[j];
    }
  }
  __syncthreads();
  // Row rank_j of Vh: conj of V's column j (tall) or of W's (wide), times
  // the phase; one warp per row, leading dimension vr.
  const T* R_ = wide ? W : V;
  const int lr = wide ? ld : k;
  for (int j = warp; j < vr; j += WARPS) {
    const T* col = R_ + j * lr;
    const T phase = j < k ? P[j] : zero;
    const bool scaled = !(re(phase) == (R)0 && im(phase) == (R)0);
    T* out = vh_out + (j < k ? rank[j] : j);
    for (int c = lane; c < n; c += 32) {
      const T x = cj(col[c]);
      out[(i64)c * vr] = scaled ? mul(x, phase) : x;
    }
  }
  if (t == 0) *status_word = (i64)status | ((i64)sweeps << 8);
}

extern "C" __global__ void __launch_bounds__(256) symtn_small_svd_f32(SmallArgs<float> a) { small_svd<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_svd_f64(SmallArgs<double> a) { small_svd<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_svd_c32(SmallArgs<Cx<float>> a) { small_svd<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_svd_c64(SmallArgs<Cx<double>> a) { small_svd<Cx<double>>(a); }
