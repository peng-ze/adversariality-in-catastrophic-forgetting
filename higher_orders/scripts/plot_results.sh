#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
python_bin=${DLN_PYTHON:-python}
export DLN_PYTHON="$python_bin"
run_root=${DLN_ROOT:?Set DLN_ROOT to the run_experiment.sh output root}
summary_root=${SUMMARY_ROOT:-"$run_root/summary"}
figure_root=${FIGURE_ROOT:-"$summary_root/figures"}
seeds=${Is:-"1 2 3 4 5"}

summary_args=("$run_root" --output "$summary_root")
if [[ -n ${DEEP_R2_FIXED_ROOT:-} ]]; then
    summary_args+=(--deep-r2-fixed-root "$DEEP_R2_FIXED_ROOT")
fi

"$python_bin" scripts/analysis/summarize_runs.py "${summary_args[@]}"
"$python_bin" scripts/analysis/plot_conclusions.py "$summary_root" \
    --seeds $seeds --output "$figure_root"

if [[ ${RUN_TRANSITION_TESTS:-0} == 1 ]]; then
    "$python_bin" scripts/validation/test_rank_transition.py "$summary_root" \
        --seeds $seeds --output "$summary_root/transition_statistics"
fi

printf 'Figures and summaries written to %s\n' "$figure_root"
