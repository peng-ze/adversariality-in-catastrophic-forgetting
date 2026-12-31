# Reproduction smoke run

Run with `/data/pz/.conda/pz` on GPU 1, using a fresh old-task model and the public `run_experiment.sh smoke` entry point.

| Setting | Value |
|---|---:|
| Width `d` | 784 |
| Depth `L` | 2 |
| Configured rank `r` | 2 |
| Derivative order `p` | 2 |
| Old-task seed | 1 |
| Old-task training | 200 epochs, 23,600 steps |
| Old-task weight decay | `1e-3` for epochs 1–133, `1e-4` for epochs 134–200 |
| New-task draws | 128 |
| Sphere-reference probes | 128 |

The saved checkpoint records the complete decay history and confirms the schedule above. The measured alignment was `642.7573` with Monte Carlo standard error `1.6020`. The full theoretical estimate was `653.7774`, giving measured/estimate `0.98314`.

For comparison, the archived five-seed paper grid contains the same `(d,L,r,p,seed)` point measured with 512 task draws and 512 reference probes. Its alignment was `644.8896`. The new training run gives `0.99669` times that observation. This is a one-configuration pipeline check, not a replacement for the full grid or its five-seed statistics.

The public `plot_results.sh` entry point was run on the smoke output and generated the accuracy scatter and summary files. A separate plot check on the archived complete grid generated the full 74 rank curves. `scripts/validation/check_implementation.py` passed its deterministic coefficient/autograd, gradient, whitening, archive, and averaging checks.
