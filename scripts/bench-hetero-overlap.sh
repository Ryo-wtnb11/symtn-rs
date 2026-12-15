#!/usr/bin/env bash
# Host/GPU overlap of one op on `Mixed` (symtn/benches/hetero_overlap.rs):
# all-Host vs all-GPU vs Mixed, release build, cpu-faer provider, the CPU
# engine pinned to <threads> workers (pass the narrowed width: cores - 1 per GPU).
# Usage: scripts/bench-hetero-overlap.sh <gpu> <threads> <out.csv> [bench flags...]
# Extra flags go to the bench: --few-large BxD --many-small BxD --min-reps N
# --max-reps N --budget-ms N (one round's window) --rule-order forward|reverse.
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
  cargo bench --locked -p symtn --no-default-features --features "$features" \
    --bench hetero_overlap -- --threads "$threads" "$@"
} > "$out"
echo "wrote $out" >&2
