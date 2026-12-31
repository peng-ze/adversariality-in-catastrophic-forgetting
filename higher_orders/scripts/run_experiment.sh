#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin=${DLN_PYTHON:-python}
mode=${1:-full}
if [[ "$mode" == -h || "$mode" == --help ]]; then
    printf 'Usage: bash scripts/run_experiment.sh [full|smoke]\n'
    printf '  full   Run the publication grid (default).\n'
    printf '  smoke  Train one D=2, r=2 model and measure p=2.\n'
    exit 0
fi
if (( $# > 1 )); then
    printf 'Usage: bash scripts/run_experiment.sh [full|smoke]\n' >&2
    exit 2
fi
output_root=${DLN_ROOT:-"output/higher_orders_${mode}"}
export DLN_ROOT="$output_root"
export DLN_DEVICE=${DLN_DEVICE:-0}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$DLN_DEVICE}
export MNIST_ROOT=${MNIST_ROOT:-data/mnist}
export DLN_PYTHON="$python_bin"
export DLN_CACHE=""
export MODES=1
export NEW_SEEDS=${NEW_SEEDS:-11100}

case "$mode" in
    full)
        export DEPTHS=${DEPTHS:-"2 3 4 5 6 7 8 9 10 12 14 16 18 20"}
        export RANKS=${RANKS:-"2 4 6 8 10"}
        export Is=${Is:-"1 2 3 4 5"}
        export P_MAX=${P_MAX:-12}
        export TASK_SAMPLES=${TASK_SAMPLES:-512}
        export TRACE_SAMPLES=${TRACE_SAMPLES:-512}
        export OLD_WEIGHT_DECAY=${OLD_WEIGHT_DECAY:-0.001}
        export OLD_DECAY_SWITCH_EPOCH=${OLD_DECAY_SWITCH_EPOCH:-133}
        export OLD_FINAL_WEIGHT_DECAY=${OLD_FINAL_WEIGHT_DECAY:-0.0001}
        export DEEP_R2_FIXED_ROOT=${DEEP_R2_FIXED_ROOT:-"${DLN_ROOT}_deep_r2_fixed"}
        ;;
    smoke)
        export DEPTHS=${DEPTHS:-2}
        export RANKS=${RANKS:-2}
        export Is=${Is:-1}
        export P_MAX=${P_MAX:-2}
        export TASK_SAMPLES=${TASK_SAMPLES:-128}
        export TRACE_SAMPLES=${TRACE_SAMPLES:-128}
        export OLD_WEIGHT_DECAY=${OLD_WEIGHT_DECAY:-0.001}
        export OLD_DECAY_SWITCH_EPOCH=${OLD_DECAY_SWITCH_EPOCH:-133}
        export OLD_FINAL_WEIGHT_DECAY=${OLD_FINAL_WEIGHT_DECAY:-0.0001}
        unset DEEP_R2_FIXED_ROOT || true
        ;;
    *)
        echo "Usage: bash scripts/run_experiment.sh [full|smoke]" >&2
        exit 2
        ;;
esac

if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Python executable not found: $python_bin" >&2
    exit 2
fi

printf 'Output root: %s\nVisible GPU: %s\nDepths: %s\nRanks: %s\nSeeds: %s\n' \
    "$DLN_ROOT" "$CUDA_VISIBLE_DEVICES" "$DEPTHS" "$RANKS" "$Is"

# Run one Trainer process at a time. Set CUDA_VISIBLE_DEVICES to an idle GPU.
bash scripts/experiment/run_trainer_grid.sh \
    --tasks.mnist.data-root "$MNIST_ROOT"

if [[ "$mode" == full ]]; then
    audit_args=("$DLN_ROOT" --depths $DEPTHS --seeds $Is
        --old-weight-decay "$OLD_WEIGHT_DECAY" --uniform-phi
        --deep-r2-fixed-root "$DEEP_R2_FIXED_ROOT"
        --output "$DLN_ROOT/audit.json")
    "$python_bin" scripts/validation/audit_grid.py "${audit_args[@]}"
fi

printf 'Experiment runs are complete. To summarize and draw figures, run:\n'
printf '  DLN_ROOT="%s" DEEP_R2_FIXED_ROOT="%s" Is="%s" bash scripts/plot_results.sh\n' \
    "$DLN_ROOT" "${DEEP_R2_FIXED_ROOT:-}" "$Is"
