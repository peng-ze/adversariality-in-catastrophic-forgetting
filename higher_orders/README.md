# Higher-order alignment reproduction

This package reproduces the MNIST deep-linear-network experiments for higher-order alignment. It uses the included LibContinual training code, the original MNIST `Whitener` and regression targets, 512 rotated new tasks per trained model, and 512 joint-sphere reference probes. The target matrix has equal nonzero singular values. The two supported entry points are `scripts/run_experiment.sh` and `scripts/plot_results.sh`. Their lower-level implementation and validation tools are grouped by purpose under `scripts/`.

The inherited `core/` runtime and the configurations used by this experiment are kept byte-for-byte from the experiment branch. The Trainer package imports its model and data registries eagerly, so unrelated runtime modules remain as dependencies. Configurations, scripts, notebooks, logs and checkpoints for other experiments are omitted from the public working tree.

## Requirements

Use Python 3.10 or newer. Install PyTorch and torchvision builds compatible with the machine's CUDA driver, then install `requirements.txt`. Activate that environment before running the scripts. They use the shell's default `python`; set `DLN_PYTHON` only when you need a different executable. By default, MNIST is read from `data/mnist` inside this package and downloaded by torchvision if absent. Set `MNIST_ROOT` to another location when needed.

Install the PyTorch and torchvision wheels that match your CUDA driver using the official PyTorch installation selector, then run `python -m pip install -r requirements.txt`.

The Trainer launches one process at a time. Set `CUDA_VISIBLE_DEVICES` to a GPU with enough free memory. Within that visible device, set `DLN_DEVICE=0`.

## Run experiments

Run the paper grid with one command:

```bash
CUDA_VISIBLE_DEVICES=0 DLN_DEVICE=0 \
DLN_ROOT=output/higher_orders_runs \
bash scripts/run_experiment.sh full
```

The grid uses depths 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18 and 20, ranks 2, 4, 6, 8 and 10, and old-task seeds 1 through 5. Each old model is trained for 200 epochs. Weight decay is 1e-3 for the first 133 epochs and 1e-4 for the remaining 67, except depth at least 12 and rank 2, which use 1e-3 throughout. The script audits the requested configurations after training. Completed runs are checked and reused by the original launcher.

Run one small configuration for a pipeline check. It trains a fresh old model with the same 133/67 weight-decay schedule used by the paper grid, then measures order two with 128 new-task draws and 128 sphere probes:

```bash
CUDA_VISIBLE_DEVICES=0 DLN_DEVICE=0 \
DLN_ROOT=output/higher_orders_smoke \
bash scripts/run_experiment.sh smoke
```

Both modes write raw runs beneath `DLN_ROOT`. Override `DEPTHS`, `RANKS`, `Is`, `P_MAX`, `TASK_SAMPLES`, `TRACE_SAMPLES` or the decay settings to run a smaller custom grid. Each grid configuration is run once per seed. Repeated seeds are independent old-task training runs.

## Summarize and plot

```bash
DLN_ROOT=output/higher_orders_runs \
DEEP_R2_FIXED_ROOT=output/higher_orders_runs_deep_r2_fixed \
Is="1 2 3 4 5" \
bash scripts/plot_results.sh
```

This summarizes raw Trainer records and writes accuracy, rank-slope and depth figures in `summary/figures`. To also run the seed-level transition tests, set `RUN_TRANSITION_TESTS=1`. For a smoke run, omit `DEEP_R2_FIXED_ROOT` and pass the seed list used for that run.

## Outputs

Each trained model retains its expanded protocol, training log, old-weight checkpoint and per-weight measurement archive. The summary contains `trainer_measurements.csv`, one row per old weight and derivative order, plus the plotted means, fitted slopes, coverage report and figures. Alignment ratios compare measured values with the full theoretical estimate. Monte Carlo errors are reported separately from the across-seed variation.

The plotting scripts need no GPU. All random seeds, sample counts, weight-decay settings and run paths are saved with the output for audit. `output/` contains generated checkpoints and logs and is excluded from Git.
