#!/usr/bin/env bash
# Host/GPU overlap of one op on `Mixed` (symtn/benches/hetero_overlap.rs):
# all-Host vs all-GPU vs Mixed, release build, cpu-faer provider, the CPU
# engine pinned to <threads> workers (pass the narrowed width: cores - 1 per GPU).
# Usage: scripts/bench-hetero-overlap.sh <gpu> <threads> <out.csv> [bench flags...]
# Extra flags go to the bench: --few-large BxD --many-small BxD --min-reps N
# --max-reps N --budget-ms N (one round's window) --rule-order forward|reverse.
# Each row runs in its own process.
set -euo pipefail
[ $# -ge 3 ] || { echo "usage: $0 <gpu> <threads> <out.csv> [bench flags...]" >&2; exit 2; }
gpu=$1 threads=$2 out=$3
shift 3
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=$gpu
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

features=cuda,cpu-faer
cargo build --release --locked -p symtn --no-default-features --features "$features" \
  --bench hetero_overlap
{
  echo "# revision=$(git rev-parse HEAD 2>/dev/null || echo unknown) features=$features gpu=$gpu"
  echo "# device=$(nvidia-smi -i "$gpu" --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo unknown)"
  echo "# host_cpus=$(nproc)"
  # One process per row (protocol settle-rounds/3); the column line once.
  rows=barrier
  for structure in few-large many-small; do
    for sym_dtype in u1:f64 u1:c64 su2:f64 su2:c64; do
      for op in scale axpby inner twist materialize qr_compact svd_compact eigh_full; do
        rows+=" $op:${sym_dtype%%:*}:$structure:${sym_dtype#*:}"
      done
    done
  done
  columns=
  for row in $rows; do
    cargo bench --locked -p symtn --no-default-features --features "$features" \
      --bench hetero_overlap -- --threads "$threads" --row "$row" "$@" |
      if [ -z "$columns" ]; then cat; else grep -v '^op,'; fi
    columns=1
  done
} > "$out"
echo "wrote $out" >&2
