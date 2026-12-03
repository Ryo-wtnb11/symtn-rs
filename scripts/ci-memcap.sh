#!/usr/bin/env bash
# usage: scripts/ci-memcap.sh <command...>
#
# Runs a CI test command in a transient systemd scope capped at 12 GiB with no
# swap, as the calling user, in the calling directory and environment. Hosted
# runners have ~16 GiB and no swap: an uncapped overrun takes the runner down
# with its log, while inside the scope the kernel kills only the test process
# and the step fails with its output intact.
#
# sudo resets the environment and the runner image's sudo refuses a bare
# --preserve-env, so the caller's exported variables are snapshotted to a
# caller-owned file and restored inside the scope before the command runs.
# The scope keeps the caller's working directory.
set -euo pipefail
env_file=$(mktemp)
export -p | grep -Ev '^declare -x (BASHOPTS|SHELLOPTS)=' > "$env_file"
exec sudo systemd-run --scope --quiet \
  --uid="$(id -u)" --gid="$(id -g)" \
  -p MemoryMax=12G -p MemorySwapMax=0 \
  -- bash -c '. "$0"; rm -f "$0"; exec "$@"' "$env_file" "$@"
