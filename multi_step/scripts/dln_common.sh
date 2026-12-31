#!/usr/bin/env bash
# Shared environment only; experiment grids stay visible in their own shell loops.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dln_python=$(command -v "${DLN_PYTHON:-python}" || command -v python3 || true)
if [[ -z "$dln_python" || ! -x "$dln_python" ]]; then
    echo "Python executable not found on PATH. Set DLN_PYTHON to override." >&2
    exit 2
fi
dln_root=${DLN_ROOT:?Set a fresh experiment output root}
dln_cache=${DLN_CACHE:-"$(pwd)/data/prepared_mnist"}
dln_mnist_root=${DLN_MNIST_ROOT:-"$(pwd)/data"}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-"$PWD/.mplconfig"}

# Optional storage guard for long grids; it does not change training parameters.
dln_wait_for_space() {
    while ! "$dln_python" -c 'import shutil,sys; sys.exit(shutil.disk_usage(sys.argv[1]).free < float(sys.argv[2])*2**30)' "$dln_root" "${DLN_MIN_FREE_GIB:-0}"; do
        echo "Waiting for ${DLN_MIN_FREE_GIB} GiB free under $dln_root" >&2
        sleep 30
    done
}

# Modes are written after training; allow both stages to reuse the same safe compactor.
dln_compact() {
    local directory=$1
    if [[ "${DLN_COMPACT_COMPLETED:-0}" == 1 && "$directory" != "$dln_root"/old/* ]]; then
        "$dln_python" tools/compact_dln_results.py "$directory" \
          --reference-root "$dln_root" "${DLN_REFERENCE_ROOT:-$dln_root}" "${DLN_EXTRA_REFERENCE_ROOT:-$dln_root}" \
          --apply --report "$directory/compression.jsonl" --workers 2
    fi
}

dln_run() {
    local directory=$1
    shift
    mkdir -p "$directory"
    local already_complete=0
    if [[ -f "$directory/done.json" ]]; then already_complete=1; else dln_wait_for_space; fi
    # The original Trainer owns every training run. No Python sweep launcher.
    "$dln_python" run_trainer.py --config config/dln_ready.yaml \
      --dln-data-cache "$dln_cache" --device-ids "${DLN_DEVICE:-0}" \
      --tasks.mnist.data-root "$dln_mnist_root" \
      --project-name dln_causal --experiment-name "$(basename "$directory")" \
      --local-log-dir "$directory/local" --dln-output "$directory" \
      --dump-path "$directory" "$@"
    if [[ "$already_complete" == 0 ]]; then dln_compact "$directory"; fi
}
