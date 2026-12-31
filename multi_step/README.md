# Multi-step DLN experiments

This repository contains the code for the accepted paper's deep-linear-network (DLN) multi-step experiments. It preserves the source repository's Git history and adds the experiment branch on top. The original checkout is not needed to run this copy.

## Requirements

- Linux, Python 3.13, PyTorch 2.9 with CUDA 12.6, and an NVIDIA GPU with enough memory for 784-wide DLNs.
- The current environment's `python` is used by default. Set `DLN_PYTHON` when the experiment environment has another executable name.
- Place the MNIST dataset under `data/mnist/MNIST/raw`. The combined runner prepares the whitened regression cache under `data/prepared_mnist` on its first run. Set `DLN_MNIST_ROOT` or `DLN_CACHE` to use other relative or absolute directories.
- Python packages used by the experiment and plotting code include PyTorch, torchvision, NumPy, SciPy, pandas, Matplotlib, PyYAML, and comet-ml.

## Run experiments

```bash
cd multi_step_public
bash scripts/run_experiments.sh
```

The script runs the standard depth/rank grid, the added-NN staircase experiment, and the paper's short GD/SGD analyses in sequence. The standard and staircase experiments have separate output roots because their old-task learning rates differ. The paper analysis reuses the standard grid's old checkpoints and GD trajectories. Existing completed runs are skipped by their manifests.

The standard grid defaults to depths `4 6 8 10`, ranks `2 4 6 8 10`, old seeds `1 2 3 4 5`, and new seed `11100`. To run a selected subset, for example:

```bash
DLN_ROOT=results/smoke \
DLN_DEVICE=0 DEPTHS="10" RANKS="10" Is="1" NEW_SEEDS="11101" \
TRAININGS="DLNFinetune SecondOrderApproximatedLossLandscape PrincipalSpaceOnly" \
CONSTRAINTS="none" bash scripts/random_rotate_dln_alignment_phase_transition_multi_step.sh
```

The staircase defaults to depth `4`, rank `10`, old seeds `1 2`, new seed `11100`, NN scales `.2 .4`, and 120,000 new-task steps. Set `RUN_STANDARD=0`, `RUN_STAIRCASE=0`, or `RUN_PAPER=0` to omit a stage from the combined runner. The underlying scripts accept grid variables such as `DEPTHS`, `RANKS`, `Is`, `NEW_SEEDS`, and `INC_STEPS`.

## Plot results

```bash
bash scripts/plot_results.sh
```

Figures and the CSV summaries used to make them are written under `$DLN_ROOT/figures`, grouped into `grid`, `mechanisms`, `staircase`, and `paper`. Geometry plots use measured checkpoints only. The analysis scripts mark incomplete grids as partial.

A one-repeat D10/r10 validation after the cleanup is recorded in [`VALIDATION.md`](VALIDATION.md). It covers GD, the quadratic rollout, and PrincipalOnly with one paired new-task seed.

## Git history

The repository retains the original `libcontinual` history and the `astra_ready_causal_dln_20260915` experiment commits. The publication cleanup is recorded as a new commit in this copy. The untouched original repository remains separate.
