#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
python_bin=$(command -v "${DLN_PYTHON:-python}" || command -v python3 || true)
if [[ -z "$python_bin" || ! -x "$python_bin" ]]; then
    echo "Python executable not found on PATH. Set DLN_PYTHON to override." >&2
    exit 2
fi
result_root=${DLN_ROOT:-results}
figure_root=${FIGURE_ROOT:-"$result_root/figures"}
export MPLCONFIGDIR=${MPLCONFIGDIR:-"$repo_root/.mplconfig"}

"$python_bin" "$repo_root/tools/plot_dln_grid.py" \
    "$result_root/standard/new" --output "$figure_root/grid"
"$python_bin" "$repo_root/tools/plot_dln_mechanisms.py" \
    "$result_root/standard/new" --output "$figure_root/mechanisms"
"$python_bin" "$repo_root/tools/plot_dln_nn_controls.py" \
    "$result_root/staircase" --output "$figure_root/staircase"
"$python_bin" "$repo_root/tools/plot_dln_paper.py" \
    "$result_root/standard/paper" --output "$figure_root/paper"
