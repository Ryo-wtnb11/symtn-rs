// Device helpers symtn's tiled scalar reductions share: one 256-thread CTA
// per tile, its job found in the table's tile prefix, and the 256 thread
// values combined by a fixed pairwise tree, so a replay with the same inputs
// and table is bitwise reproducible (no atomics, no scheduling-dependent
// order). Prepended to each kernel source with `concat!(include_str!(..))`;
// NVRTC compiles with --fmad=false and no fast math.
typedef long long i64;
template <typename R> struct Cx { R re, im; };
enum : int { THREADS = 256 };

// The job of `tile`: the last one whose first tile is at or before it, by
// binary search of the exclusive prefix `tprefix[0..=n_jobs]`.
__device__ inline i64 tile_job(const i64* tprefix, i64 n_jobs, i64 tile) {
  i64 lo = 0, hi = n_jobs - 1;
  while (lo < hi) {
    i64 mid = (lo + hi + 1) / 2;
    if (tprefix[mid] <= tile) lo = mid; else hi = mid - 1;
  }
  return lo;
}

// The maximum of two magnitudes, NaN if either is.
__device__ inline double nan_max(double a, double b) {
  if (a != a) return a;
  if (b != b) return b;
  return a > b ? a : b;
}

struct SumOp { __device__ double operator()(double a, double b) const { return a + b; } };
struct MaxOp { __device__ double operator()(double a, double b) const { return nan_max(a, b); } };

// Combines one value per thread by adjacent pairs, eight levels, and returns
// the total to every thread. `sh` holds THREADS doubles; every thread of the
// CTA must call this (it contains barriers), and `sh` is free again on return.
template <typename Op> __device__ inline double tree(double* sh, double v, Op op) {
  sh[threadIdx.x] = v;
  __syncthreads();
  for (int w = 1; w < THREADS; w *= 2) {
    if ((threadIdx.x & (2 * w - 1)) == 0) sh[threadIdx.x] = op(sh[threadIdx.x], sh[threadIdx.x + w]);
    __syncthreads();
  }
  double total = sh[0];
  __syncthreads();
  return total;
}
