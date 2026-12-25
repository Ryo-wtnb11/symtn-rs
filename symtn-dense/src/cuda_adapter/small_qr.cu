// symtn small QR (compact, full or null basis; of a block or of its stored
// transpose): one 256-thread CTA per job of a small-factor table
// (symtn-dense/src/cuda_small_factor_table.rs documents the encoding), the
// job's whole m x n block in dynamic shared memory, no padding. The columns of
// Q past the block's own pass through a few slots after it, one warp each.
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

// 1/z (zladiv(1, z) without its range guard: the block is prescaled).
__device__ inline float  recip(float z)  { return 1.0f / z; }
__device__ inline double recip(double z) { return 1.0 / z; }
template <typename R> __device__ inline Cx<R> recip(Cx<R> z) {
  R d = z.re * z.re + z.im * z.im;
  return {z.re / d, -z.im / d};
}


// LAPACK's safe range for squared norms, sqrt(safmin/eps) and its inverse,
// rounded inward to powers of two: the block-wide scale keeps R and the
// trailing updates in range; each reflector scales its own column too.
__device__ inline float  small_bound(float)  { return 0x1p-51f; }
__device__ inline double small_bound(double) { return 0x1p-484; }
__device__ inline int big_exponent(float)  { return 51; }
__device__ inline int big_exponent(double) { return 484; }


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


template <typename T>
__device__ void small_qr(const SmallArgs<T>& a) {
  typedef typename Lane<T>::R R;
  extern __shared__ __align__(16) unsigned char smem[];
  R* red = (R*)smem;
  T* broadcast = (T*)(smem + BROADCAST);
  const i64* table = a.table;
  const i64 jobs = table[0];
  const i64 job = table[HEADER + JOB_WORDS * jobs + blockIdx.x];
  const i64* w = table + HEADER + JOB_WORDS * job;
  const int m = (int)w[J_M], n = (int)w[J_N], k = min(m, n);
  // The columns q0..q1 of the m x m Q the form returns; R has qn rows.
  const int columns = (int)table[FORM] >> 1;
  const bool transposed = table[FORM] & 1;
  const int q0 = columns == QR_NULL ? k : 0;
  const int q1 = columns == QR_COMPACT ? k : m;
  const int qn = q1 - q0;
  const int slots = (int)w[J_SLOTS];
  T* A = (T*)(smem + SCRATCH);
  T* extra = A + m * n;
  T* tau = extra + m * slots;
  T* beta = tau + k;
  const T* src = a.src + w[J_SRC];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const T zero = make<T>(0, 0), one = make<T>(1, 0);

  // Load, and scale by 2^e (exact) when the largest entry lies outside the
  // safe range, so R and the trailing updates stay in range.
  R amax = 0;
  for (int i = t; i < m * n; i += THREADS) {
    T x = transposed ? src[i / m + (i % m) * n] : src[i];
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

  // R (qn x n, ld qn), gauged, unscaled: the upper trapezoid only; the zeroed
  // output keeps the rest. A null basis has none.
  if (columns != QR_NULL) {
    T* r_out = a.right + w[J_B];
    for (int c = warp; c < n; c += WARPS) {
      for (int j = lane; j <= min(c, k - 1); j += 32) {
        T x = j == c ? beta[j] : A[j + c * m];
        if (re(beta[j]) < 0) x = neg(x);
        r_out[transposed ? c + j * n : j + c * qn] = scale2(x, -e);
      }
    }
  }
  __syncthreads();
  T* q_out = a.left + w[J_A];
  // Columns k..q1 of Q = H_0 ... H_{k-1}: each warp with a slot forms every
  // slots-th of them from its unit vector and writes it out. The warps share
  // only the reflectors, which nobody writes meanwhile.
  if (warp < slots) {
    T* x = extra + warp * m;
    for (int c = k + warp; c < q1; c += slots) {
      for (int r = lane; r < m; r += 32) x[r] = r == c ? one : zero;
      __syncwarp();
      for (int i = k - 1; i >= 0; --i) {
        if (re(tau[i]) != 0 || im(tau[i]) != 0) reflect(A + i * m, x, i, m, tau[i], lane);
        // The next reflector gives the rows to other lanes.
        __syncwarp();
      }
      for (int r = lane; r < m; r += 32) q_out[transposed ? c - q0 + r * qn : r + (c - q0) * m] = x[r];
      __syncwarp();
    }
  }
  if (columns == QR_NULL) return;
  __syncthreads();

  // ung2r: columns 0..k of Q, accumulated backward in the reflectors' place.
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

  // Columns 0..k of Q (ld m), gauged by the diagonal of R.
  for (int idx = t; idx < m * k; idx += THREADS) {
    const int r = idx % m, c = idx / m;
    const T x = re(beta[c]) < 0 ? neg(A[idx]) : A[idx];
    q_out[transposed ? c + r * qn : idx] = x;
  }
}

extern "C" __global__ void __launch_bounds__(256) symtn_small_qr_f32(SmallArgs<float> a) { small_qr<float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_qr_f64(SmallArgs<double> a) { small_qr<double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_qr_c32(SmallArgs<Cx<float>> a) { small_qr<Cx<float>>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_small_qr_c64(SmallArgs<Cx<double>> a) { small_qr<Cx<double>>(a); }
