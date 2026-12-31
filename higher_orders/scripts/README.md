# Script layout

- `run_experiment.sh` starts a complete grid or one smoke configuration.
- `plot_results.sh` summarizes finished runs, generates figures, and optionally runs the rank-transition tests.
- `experiment/` contains the Trainer launcher and its environment helper.
- `analysis/` contains the synthetic experiment/plot helper, run summarizer, and conclusion figure code.
- `validation/` contains equation/autograd checks, whitening and decay checks, completed-grid audit, and the seed-level transition test.
- `internal/` contains the run-completion/protocol checker and the shared training-grid policy used by the launcher, audit, and summarizer.

The files in `internal/` are imported by multiple entry points and should not be run directly.
