// Device helpers symtn's tiled scalar reductions share: one 256-thread CTA
// per tile, its job found in the table's tile prefix, and the 256 thread
// values combined by a fixed pairwise tree, so a replay with the same inputs
// and table is bitwise reproducible (no atomics, no scheduling-dependent
// order). Prepended to each kernel source with `concat!(include_str!(..))`;
// NVRTC compiles with --fmad=false and no fast math.
typedef long long i64;
template <typename R> struct Cx { R re, im; };
enum : int { THREADS = 256 };

// The real lane R of a payload T, and that lane's MAX_EXP.
template <typename T> struct Lane;
template <> struct Lane<float> { typedef float R; enum : int { MAX_EXP = 128 }; };
template <> struct Lane<double> { typedef double R; enum : int { MAX_EXP = 1024 }; };
template <> struct Lane<Cx<float>> { typedef float R; enum : int { MAX_EXP = 128 }; };
template <> struct Lane<Cx<double>> { typedef double R; enum : int { MAX_EXP = 1024 }; };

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
template <typename V> __device__ inline V nan_max(V a, V b) {
  if (a != a) return a;
  if (b != b) return b;
  return a > b ? a : b;
}

struct SumOp { template <typename V> __device__ V operator()(V a, V b) const { return a + b; } };
struct MaxOp { template <typename V> __device__ V operator()(V a, V b) const { return nan_max(a, b); } };

// Combines one value per thread by adjacent pairs, eight levels, in the type
// of `v`, and returns the total to every thread. `sh` holds THREADS values;
// every thread of the CTA must call this (it contains barriers), and `sh` is
// free again on return.
template <typename V, typename Op> __device__ inline V tree(V* sh, V v, Op op) {
  sh[threadIdx.x] = v;
  __syncthreads();
  for (int w = 1; w < THREADS; w *= 2) {
    if ((threadIdx.x & (2 * w - 1)) == 0) sh[threadIdx.x] = op(sh[threadIdx.x], sh[threadIdx.x + w]);
    __syncthreads();
  }
  V total = sh[0];
  __syncthreads();
  return total;
}
