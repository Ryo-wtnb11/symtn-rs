// symtn descriptor-table move kernel: one launch of each entry replays its
// part of one wave of a `CudaMoveTableHost` (symtn-dense/src/cuda_move_table.rs
// documents the encoding): symtn_recouple_* the Recouple items, symtn_move_*
// every other kind. Compiled by NVRTC with --fmad=false and no fast math, so every
// operation is the IEEE operation the Host's Rust code performs, in its order.
typedef long long i64;
template <typename R> struct Cx { R re, im; };

__device__ inline float  re_of(float x)  { return x; }
__device__ inline double re_of(double x) { return x; }
template <typename R> __device__ inline R re_of(Cx<R> x) { return x.re; }

// θ is stored as the bit pattern of the payload's real lane.
template <typename R> __device__ inline R theta_of(i64 bits);
template <> __device__ inline float theta_of<float>(i64 bits) {
  return __int_as_float((int)(bits & 0xffffffffLL));
}
template <> __device__ inline double theta_of<double>(i64 bits) {
  return __longlong_as_double(bits);
}

// A real-lane scale is componentwise, as num_complex's `Complex * T`.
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

__device__ inline float  cj(float x)  { return x; }
__device__ inline double cj(double x) { return x; }
template <typename R> __device__ inline Cx<R> cj(Cx<R> x) { return {x.re, -x.im}; }

__device__ inline bool is_one(float x)  { return x == 1.0f; }
__device__ inline bool is_one(double x) { return x == 1.0; }
template <typename R> __device__ inline bool is_one(Cx<R> x) { return x.re == (R)1 && x.im == (R)0; }

enum : int { K_MOVE = 0, K_ZERO = 1, K_PACK = 2, K_SCATTER = 3, K_RECOUPLE = 4 };
// RECOUPLE_MAX_RANK in cuda_move_table.rs.
enum : int { MAX_RECOUPLE_RANK = 16 };
// F_SECOND: the item belongs to a paired table's second transform, which
// reads src2 and coef2 and writes dst2.
enum : int { F_COEF_UNIT = 1, F_HAS_THETA = 2, F_TRANSPOSE = 4, F_CONJ = 8, F_SECOND = 16 };
enum : int { H_ITEMS = 2, H_PREFIX = 3, H_GEOM = 4, H_SEGS = 5, H_TPREFIX = 6 };
enum : int { BETA_OVERWRITE = 0, BETA_ACCUMULATE = 1, BETA_SCALE = 2 };

// Field order and types match `MoveArgs<D>` in move_kernel.rs (repr(C)).
template <typename T> struct Args {
  const T* src; T* dst; T* ws_src; const T* ws_dst; const T* coef; const i64* table;
  const T* src2; T* dst2; const T* coef2;
  i64 seg_base; i64 seg_count;
  i64 members; i64 member; i64 stride_src; i64 stride_dst; i64 stride_src2; i64 stride_dst2;
  T alpha; T beta;
  int beta_mode; int alpha_zero;
};

__device__ inline int kind_of(const i64* it)  { return (int)(it[0] & 0xff); }
__device__ inline int rank_of(const i64* it)  { return (int)((it[0] >> 8) & 0xff); }
__device__ inline int flags_of(const i64* it) { return (int)((it[0] >> 24) & 0xff); }
__device__ inline bool second_of(const i64* it) { return (flags_of(it) & F_SECOND) != 0; }
template <typename T> __device__ inline const T* src_of(const Args<T>& a, const i64* it) {
  return second_of(it) ? a.src2 : a.src;
}
template <typename T> __device__ inline T* dst_of(const Args<T>& a, const i64* it) {
  return second_of(it) ? a.dst2 : a.dst;
}
template <typename T> __device__ inline const T* coef_of_item(const Args<T>& a, const i64* it) {
  return second_of(it) ? a.coef2 : a.coef;
}

// The Host's TransformScale: α' = α·θ; α' == 1 ? x·c : (α'·c)·x, c real-lane.
template <typename T, typename R>
__device__ inline T scaled(const Args<T>& a, const i64* it, T x) {
  int flags = flags_of(it);
  T al = a.alpha;
  if (flags & F_HAS_THETA) al = scl(al, theta_of<R>(it[6]));
  bool unit = (flags & F_COEF_UNIT) != 0;
  R c = unit ? (R)1 : re_of(coef_of_item(a, it)[it[5]]);
  if (is_one(al)) return unit ? x : scl(x, c);
  return mul(scl(al, c), x);
}

template <typename T> __device__ inline void put(const Args<T>& a, T* d, T y) {
  if (a.beta_mode == BETA_OVERWRITE) *d = y;
  else if (a.beta_mode == BETA_ACCUMULATE) *d = add(*d, y);
  else *d = add(mul(a.beta, *d), y);
}

// β·dst: zeros under overwrite (the destination is never read), nothing under
// accumulate.
template <typename T> __device__ inline void put_zero(const Args<T>& a, T* d) {
  if (a.beta_mode == BETA_OVERWRITE) *d = T{};
  else if (a.beta_mode == BETA_SCALE) *d = mul(a.beta, *d);
}

// The workspace keeps the members of one column together, as the rows of one
// GEMM over all of them: position base + i of an item's column [base, base + n)
// is members * base + member * n + i, so its base moves by this much (not at
// all for one member). n is the whole item's, whatever tile or segment runs.
template <typename T> __device__ inline i64 column_shift(const Args<T>& a, const i64* it, i64 base) {
  return (a.members - 1) * base + a.member * it[1];
}

template <typename T> __device__ inline const T* read_base(const Args<T>& a, const i64* it) {
  return kind_of(it) == K_SCATTER ? a.ws_dst + column_shift(a, it, it[3]) : src_of(a, it);
}

template <typename T> __device__ inline T* write_base(const Args<T>& a, const i64* it) {
  return kind_of(it) == K_PACK ? a.ws_src + column_shift(a, it, it[2]) : dst_of(a, it);
}

// One element of item `it` at destination position dp and source position sp.
template <typename T, typename R>
__device__ inline void element(const Args<T>& a, const i64* it, i64 dp, i64 sp) {
  int kind = kind_of(it);
  if (kind == K_PACK) {
    if (a.alpha_zero) return;
    T x = src_of(a, it)[sp];
    write_base(a, it)[dp] = (flags_of(it) & F_CONJ) ? cj(x) : x;
    return;
  }
  T* dst = dst_of(a, it);
  if (kind == K_ZERO || a.alpha_zero) { put_zero(a, dst + dp); return; }
  T x = read_base(a, it)[sp];
  if (flags_of(it) & F_CONJ) x = cj(x);
  put(a, dst + dp, scaled<T, R>(a, it, x));
}

// One element k of a Recouple item: α′·Σ_j U[i, j]·[conj] x_j, summed in
// source-list order by this one thread, then written as a scatter writes. U is
// read as a full payload scalar and multiplied as the Host's GEMM multiplies
// (`coefficient_as_data`), so every recoupling route treats non-finite data
// alike. Zero entries of U are multiplied, not skipped: a NaN source reaches
// every destination tree, as in the GEMM.
//
// RK is the item's rank when it is small enough to unroll, so the decoded
// index lives in registers while every source tree is read; RK < 0 is the
// runtime-rank fallback (up to MAX_RECOUPLE_RANK). The source loop is
// unrolled so independent source loads are in flight together; the sum
// itself stays one add after another in list order.
template <typename T, typename R, int RK>
__device__ void recouple(const Args<T>& a, const i64* it, const i64* geom, i64 k) {
  const int rank = RK >= 0 ? RK : rank_of(it);
  i64 index[RK > 0 ? RK : (RK == 0 ? 1 : MAX_RECOUPLE_RANK)];
  const i64* gm = geom + it[4];
  i64 dp = it[2];
#pragma unroll
  for (int r = 0; r < (RK >= 0 ? RK : MAX_RECOUPLE_RANK); ++r) {
    if (r >= rank) break;
    index[r] = k % gm[r]; k /= gm[r];
    dp += index[r] * gm[rank + r];
  }
  if (a.alpha_zero) { put_zero(a, dst_of(a, it) + dp); return; }
  bool conj = (flags_of(it) & F_CONJ) != 0;
  int count = (int)((unsigned long long)it[0] >> 32);
  const T* u = coef_of_item(a, it) + it[5];
  const T* src = src_of(a, it);
  const i64* source = geom + it[7];
  T acc{};
#pragma unroll 4
  for (int j = 0; j < count; ++j) {
    const i64* tree = source + (i64)j * (rank + 1);
    i64 sp = tree[0];
#pragma unroll
    for (int r = 0; r < (RK >= 0 ? RK : MAX_RECOUPLE_RANK); ++r) {
      if (r >= rank) break;
      sp += index[r] * tree[1 + r];
    }
    T x = src[sp];
    T term = mul(u[j], conj ? cj(x) : x);
    acc = j == 0 ? term : add(acc, term);
  }
  put(a, dst_of(a, it) + dp, scaled<T, R>(a, it, acc));
}

template <typename T, typename R>
__device__ inline void recouple_element(const Args<T>& a, const i64* it, const i64* geom, i64 k) {
  switch (rank_of(it)) {
    case 0: recouple<T, R, 0>(a, it, geom, k); break;
    case 1: recouple<T, R, 1>(a, it, geom, k); break;
    case 2: recouple<T, R, 2>(a, it, geom, k); break;
    case 3: recouple<T, R, 3>(a, it, geom, k); break;
    case 4: recouple<T, R, 4>(a, it, geom, k); break;
    default: recouple<T, R, -1>(a, it, geom, k); break;
  }
}

// A 32×32 sub-tile of an item whose destination-fast axis is 0 and
// source-fast axis is 1: read along axis 1 into shared memory, write along
// axis 0, so both global sides coalesce.
template <typename T, typename R>
__device__ void transpose_tile(const Args<T>& a, const i64* it, const i64* geom, i64 t) {
  __shared__ T sh[32][33];
  int kind = kind_of(it), rank = rank_of(it), flags = flags_of(it);
  const i64* gm = geom + it[4];
  i64 d0 = gm[0], d1 = gm[1];
  i64 nt0 = (d0 + 31) / 32, nt1 = (d1 + 31) / 32;
  i64 t0 = t % nt0; t /= nt0;
  i64 t1 = t % nt1; t /= nt1;
  i64 dp = it[2], sp = it[3];
  for (int r = 2; r < rank; ++r) {
    i64 i = t % gm[r]; t /= gm[r];
    dp += i * gm[rank + r]; sp += i * gm[2 * rank + r];
  }
  i64 ds0 = gm[rank], ds1 = gm[rank + 1], ss0 = gm[2 * rank], ss1 = gm[2 * rank + 1];
  int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
  if (a.alpha_zero) {  // block-uniform: no source read, no barrier
    if (kind == K_PACK) return;
    for (int e = 0; e < 4; ++e) {
      int l1 = ty + 8 * e; i64 i0 = t0 * 32 + tx, i1 = t1 * 32 + l1;
      if (i0 < d0 && i1 < d1) put_zero(a, dst_of(a, it) + dp + i0 * ds0 + i1 * ds1);
    }
    return;
  }
  const T* src = read_base(a, it);
  for (int e = 0; e < 4; ++e) {
    int l0 = ty + 8 * e; i64 i0 = t0 * 32 + l0, i1 = t1 * 32 + tx;
    if (i0 < d0 && i1 < d1) {
      T x = src[sp + i0 * ss0 + i1 * ss1];
      sh[l0][tx] = (flags & F_CONJ) ? cj(x) : x;
    }
  }
  __syncthreads();
  T* dst = write_base(a, it);
  for (int e = 0; e < 4; ++e) {
    int l1 = ty + 8 * e; i64 i0 = t0 * 32 + tx, i1 = t1 * 32 + l1;
    if (i0 < d0 && i1 < d1) {
      T* d = dst + dp + i0 * ds0 + i1 * ds1;
      if (kind == K_PACK) *d = sh[tx][l1];
      else put(a, d, scaled<T, R>(a, it, sh[tx][l1]));
    }
  }
}

// The last item in [lo, hi) whose prefix is at or before g (prefix[lo] <= g).
__device__ inline unsigned last_at_or_before(const i64* prefix, unsigned lo, unsigned hi, i64 g) {
  unsigned r = hi - 1;
  while (lo < r) { unsigned mid = (lo + r + 1) / 2; if (prefix[mid] <= g) lo = mid; else r = mid - 1; }
  return lo;
}

template <typename T, typename R>
__device__ void move_tile(const Args<T>& a) {
  const i64* h = a.table;
  const i64* items = h + h[H_ITEMS];
  const i64* prefix = h + h[H_PREFIX];
  const i64* geom = h + h[H_GEOM];
  const i64* segs = h + h[H_SEGS];
  const i64* tprefix = h + h[H_TPREFIX];
  // This block's tile, as a global tile index; its segment is the last one
  // of the wave starting at or before it.
  i64 t = tprefix[a.seg_base] + (i64)blockIdx.x;
  i64 lo = a.seg_base, hi = a.seg_base + a.seg_count - 1;
  while (lo < hi) { i64 mid = (lo + hi + 1) / 2; if (tprefix[mid] <= t) lo = mid; else hi = mid - 1; }
  i64 local = t - tprefix[lo];
  unsigned ib = (unsigned)(segs[lo] & 0xffffffffLL);
  unsigned ie = (unsigned)((unsigned long long)segs[lo] >> 32);
  if (ie - ib == 1 && (flags_of(items + 8 * (i64)ib) & F_TRANSPOSE)) {
    transpose_tile<T, R>(a, items + 8 * (i64)ib, geom, local);
    return;
  }
  i64 gbase = prefix[ib] + 1024 * local, gend = prefix[ie];
  // The tile's own items, found once per block: the run may hold thousands
  // of items, a tile only those overlapping its 1024 elements.
  __shared__ unsigned tile_first, tile_past;
  if (threadIdx.x == 0) {
    i64 last = (gbase + 1024 < gend ? gbase + 1024 : gend) - 1;
    tile_first = last_at_or_before(prefix, ib, ie, gbase);
    tile_past = last_at_or_before(prefix, tile_first, ie, last) + 1;
  }
  __syncthreads();
  for (int e = 0; e < 4; ++e) {
    i64 g = gbase + threadIdx.x + 256 * e;
    if (g >= gend) break;
    unsigned l = last_at_or_before(prefix, tile_first, tile_past, g);
    const i64* it = items + 8 * (i64)l;
    int rank = rank_of(it);
    const i64* gm = geom + it[4];
    i64 k = g - prefix[l], dp = it[2], sp = it[3];
    for (int r2 = 0; r2 < rank; ++r2) {
      i64 i = k % gm[r2]; k /= gm[r2];
      dp += i * gm[rank + r2]; sp += i * gm[2 * rank + r2];
    }
    element<T, R>(a, it, dp, sp);
  }
}

// The recouple entry: a launch over runs of Recouple items only, one element
// per thread (RECOUPLE_TILE in cuda_move_table.rs). Kept apart from
// move_tile so the recouple loop's registers do not lower the occupancy of
// plain moves.
template <typename T, typename R>
__device__ void recouple_tile(const Args<T>& a) {
  const i64* h = a.table;
  const i64* items = h + h[H_ITEMS];
  const i64* prefix = h + h[H_PREFIX];
  const i64* geom = h + h[H_GEOM];
  const i64* segs = h + h[H_SEGS];
  const i64* tprefix = h + h[H_TPREFIX];
  i64 t = tprefix[a.seg_base] + (i64)blockIdx.x;
  i64 lo = a.seg_base, hi = a.seg_base + a.seg_count - 1;
  while (lo < hi) { i64 mid = (lo + hi + 1) / 2; if (tprefix[mid] <= t) lo = mid; else hi = mid - 1; }
  i64 local = t - tprefix[lo];
  unsigned ib = (unsigned)(segs[lo] & 0xffffffffLL);
  unsigned ie = (unsigned)((unsigned long long)segs[lo] >> 32);
  i64 gbase = prefix[ib] + 256 * local, gend = prefix[ie];
  __shared__ unsigned tile_first, tile_past;
  if (threadIdx.x == 0) {
    i64 last = (gbase + 256 < gend ? gbase + 256 : gend) - 1;
    tile_first = last_at_or_before(prefix, ib, ie, gbase);
    tile_past = last_at_or_before(prefix, tile_first, ie, last) + 1;
  }
  __syncthreads();
  i64 g = gbase + threadIdx.x;
  if (g >= gend) return;
  unsigned l = last_at_or_before(prefix, tile_first, tile_past, g);
  recouple_element<T, R>(a, items + 8 * (i64)l, geom, g - prefix[l]);
}

// The launch's operands at member m: the table describes one member, and m
// moves the operand bases by m strides and the workspace columns by
// column_shift.
template <typename T> __device__ inline Args<T> at_member(Args<T> a, i64 m) {
  a.member = m;
  a.src += m * a.stride_src; a.dst += m * a.stride_dst;
  a.src2 += m * a.stride_src2; a.dst2 += m * a.stride_dst2;
  return a;
}

// The grid's x-dimension is the tiles of one member and its y-dimension the
// members, which the loop strides over when they outnumber the grid's limit.
// The barrier keeps one member's shared arrays from the next one's.
template <typename T, typename R> __device__ void recouple_members(const Args<T>& a) {
  for (i64 m = blockIdx.y; m < a.members; m += gridDim.y) {
    recouple_tile<T, R>(at_member(a, m));
    __syncthreads();
  }
}
template <typename T, typename R> __device__ void move_members(const Args<T>& a) {
  for (i64 m = blockIdx.y; m < a.members; m += gridDim.y) {
    move_tile<T, R>(at_member(a, m));
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(256) symtn_recouple_f32(Args<float> a) { recouple_members<float, float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_recouple_f64(Args<double> a) { recouple_members<double, double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_recouple_c32(Args<Cx<float>> a) { recouple_members<Cx<float>, float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_recouple_c64(Args<Cx<double>> a) { recouple_members<Cx<double>, double>(a); }

extern "C" __global__ void __launch_bounds__(256) symtn_move_f32(Args<float> a) { move_members<float, float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_move_f64(Args<double> a) { move_members<double, double>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_move_c32(Args<Cx<float>> a) { move_members<Cx<float>, float>(a); }
extern "C" __global__ void __launch_bounds__(256) symtn_move_c64(Args<Cx<double>> a) { move_members<Cx<double>, double>(a); }
