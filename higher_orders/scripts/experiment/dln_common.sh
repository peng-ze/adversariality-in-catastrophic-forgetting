#!/usr/bin/env bash
# Shared environment only; experiment grids stay visible in their own shell loops.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
dln_python=${DLN_PYTHON:-python}
dln_root=${DLN_ROOT:?Set a fresh experiment output root}
dln_cache=${DLN_CACHE-/data/pz/dln_multi_step_mnist_unified_20260910/data}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/dln_causal_matplotlib}

dln_run() {
    local directory=$1
    shift
    mkdir -p "$directory"
    local cache_args=()
    if [[ -n "$dln_cache" ]]; then
        cache_args=(--dln-data-cache "$dln_cache")
    fi
    # The original Trainer owns every training run. No Python sweep launcher.
    "$dln_python" run_trainer.py --config config/dln_ready.yaml \
      "${cache_args[@]}" --device-ids "${DLN_DEVICE:-0}" \
      --project-name dln_causal --experiment-name "$(basename "$directory")" \
      --local-log-dir "$directory/local" --dln-output "$directory" \
      --dump-path "$directory" "$@"
}
