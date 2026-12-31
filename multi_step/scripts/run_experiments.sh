#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=$(command -v "${DLN_PYTHON:-python}" || command -v python3 || true)
device=${DLN_DEVICE:-0}
output_root=${DLN_ROOT:-results}
mnist_root=${DLN_MNIST_ROOT:-"$repo_root/data"}
cache_root=${DLN_CACHE:-"$repo_root/data/prepared_mnist"}

if [[ -z "$python_bin" || ! -x "$python_bin" ]]; then
    echo "Python executable not found on PATH. Set DLN_PYTHON to override." >&2
    exit 2
fi

export DLN_PYTHON="$python_bin"
export DLN_DEVICE="$device"
export DLN_MNIST_ROOT="$mnist_root"
export DLN_CACHE="$cache_root"

if [[ ! -f "$cache_root/data.pt" || ! -f "$cache_root/preparation.json" ]]; then
    raw_data="$mnist_root/MNIST/raw"
    if [[ ! -f "$raw_data/train-images-idx3-ubyte" || ! -f "$raw_data/train-labels-idx1-ubyte" ]]; then
        echo "MNIST raw files are missing under $raw_data" >&2
        exit 2
    fi
    "$python_bin" "$repo_root/tools/prepare_dln_mnist.py" \
        --data "$raw_data" --output "$cache_root" --device "cuda:$device"
fi

if [[ "${RUN_STANDARD:-1}" == 1 ]]; then
    DLN_ROOT="$output_root/standard" bash "$repo_root/scripts/random_rotate_dln_alignment_phase_transition_multi_step.sh"
fi

if [[ "${RUN_STAIRCASE:-1}" == 1 ]]; then
    DLN_ROOT="$output_root/staircase" bash "$repo_root/scripts/random_rotate_dln_principal_nn.sh"
fi

if [[ "${RUN_PAPER:-1}" == 1 ]]; then
    DLN_ROOT="$output_root/standard" bash "$repo_root/scripts/random_rotate_dln_paper.sh"
fi
