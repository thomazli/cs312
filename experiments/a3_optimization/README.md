# Assignment 3 Starters

Complete the repository's [setup guide](../../README.md) first. These launchers
use your environment and W&B project from `utils.py`; training still uses the
default recipe unless a starter explicitly overrides it. Run commands from
the repository root. Review each file before launching its sweep.

## Problems

- [p1_mode_connectivity.py](p1_mode_connectivity.py): train a shared prefix,
  fork model and optimizer state with different batch orders, then measure
  interpolation and ensemble losses.
- [p2_river_valley.py](p2_river_valley.py): compare schedules, evaluation-only
  parameter EMAs, temporary LR dips, and horizon-free schedules.
- [p3_edge_of_stability.py](p3_edge_of_stability.py): full-batch and minibatch
  starters with raw or Adam-preconditioned sharpness logging.
- [p4_inside_the_hessian.py](p4_inside_the_hessian.py): measure the supplied
  checkpoints, rescale parameters, and continue with projected gradients.

For Problem 1, run the stages in order and wait for each to finish before
starting the next:

```bash
uv run python -m experiments.a3_optimization.p1_mode_connectivity prefix
uv run python -m experiments.a3_optimization.p1_mode_connectivity branches
uv run python -m experiments.a3_optimization.p1_mode_connectivity measure
```

To run these dependencies automatically and generate figures and an HTML report:

```bash
uv run python -m experiments.a3_optimization.check_p1
uv run python -m experiments.a3_optimization.run_p1 --ablations
```

`check_p1` runs the trainer/connectivity tests on a Modal CPU worker using the
repository's pinned dependencies. `run_p1` launches up to four H100 training
workers at once, waits for prefix and branch completion, and evaluates all 30
baseline cells. `--ablations` adds half-LR, double-batch, and linear-schedule
comparisons on selected cells. The double-batch comparisons halve update
coordinates to match baseline token counts. Experiment logging goes directly to
files, with W&B disabled. Configure Modal as described in the setup guide, or set
`DL_ALCHEMY_MODAL_ENVIRONMENT` before running.

Job manifests and measurements are saved under `results/p1/`; rerunning reuses
recorded jobs and completed measurements. Figures (PNG/PDF), a measurement CSV,
and `report.html` are written there. To regenerate figures from existing data:

```bash
uv run python -m experiments.a3_optimization.plot_p1
```

Problems 2 and 3 submit detached training jobs:

```bash
uv run python -m experiments.a3_optimization.p2_river_valley
uv run python -m experiments.a3_optimization.p3_edge_of_stability
```

For the complete Problem 2 comparisons with file logging and a local report:

```bash
uv run python -m experiments.a3_optimization.run_p2
```

This submits up to four H100 workers, saves job IDs, and collects results under
`results/p2/`. It compares the four starter schedules with EMA decays
`0.9, 0.99, 0.999`, four dip/rewarmup interventions, and the fixed inverse-square-root
and SGDR schedules at 2,350, 4,700, and 9,375 updates. Budget-specific linear,
cosine, and WSD references use fractional epochs over the same training subset.
Short-budget linear references and the best central-LR full-budget schedule also
check peak LRs `0.0015` and `0.006`. There are 22 runs in total.

The runner uses `train(config, metrics_callback=...)` to persist train loss,
the learning rate actually used for each update, validation loss, and EMA losses
without W&B. Remote histories and final results are retained on the user Volume
under `/a3-p2/`. Rerunning reuses the saved job manifests and completed files.
To rebuild the PNG/PDF figures, CSV, and HTML report from collected results:

```bash
uv run python -m experiments.a3_optimization.plot_p2
```

To fetch finished runs and refresh a preliminary report without waiting for the
remaining jobs or submitting new work, run:

```bash
uv run python -m experiments.a3_optimization.run_p2 --status
```

Problem 4 has separate measurement/training stages, listed at the top of its
starter. For example, `a` measures the provided AdamW checkpoints; after those
jobs finish, `fetch` downloads the results:

```bash
uv run python -m experiments.a3_optimization.p4_inside_the_hessian a
uv run python -m experiments.a3_optimization.p4_inside_the_hessian fetch
```

Hessian probes are substantially more expensive than ordinary evaluation. The
starters document approximate costs. Problem 4 writes results to your writable
Modal Volume and fetches them into `results/` in this directory. Those outputs
and plots are ignored by Git and excluded from Modal source uploads.

## Training Controls

Problems 3 and 4 can be launched, recorded, and plotted together:

```bash
uv run python -m experiments.a3_optimization.run_p34
uv run python -m experiments.a3_optimization.run_p34 --status
```

The first command verifies the supplied checkpoints and runs all numerical checks
before submitting work. It submits 22 Problem 3 runs (the three full-batch cases,
the minibatch baseline, and 18 one-variable changes) and 27 initial Problem 4 calls.
The latter include 13 checkpoint studies, four prediction-preserving rescalings,
six projected continuations, and four coordinate-training runs. Four dependent
final-curvature studies launch after their training completes: 53 calls in total.
All Hessian probes use the prescribed 64 held-out rows. The random-partition
baselines match the real block cardinalities; spectra use four Lanczos runs at
the four prescribed checkpoints, and every checkpoint includes trace-square probes.

Jobs are detached; manifests are in `results/p34_jobs.json`. Histories and results
are also retained on the writable Modal Volume under `/a3-p34/`. The collector
refreshes `results/p3/report.html` and `results/p4/report.html` as calls finish,
including CSV/JSON summaries and PNG/PDF figures. `--status` fetches completed
calls without waiting or launching work. `--watch` resumes collection and starts
the dependent measurements as their training finishes; it does not repeat preflight
or resubmit the initial sweep.

Problem 4's training-time intervention uses `coordinate_model.CoordinateLM` and
`CoordinateAdamW`: the head is stored as `theta = W / gain`, while prediction,
Adam moments, clipping, decay, and updates use the physical weights `W`. This is
a controlled change of parameter coordinates, not a claim of better optimization.
The numerical preflight verifies agreement of the resulting training predictions.

- `fork_from_run` and `fork_from_step`: load another run's kept checkpoint,
  including optimizer and RNG state, while keeping the new config's optimizer
  hyperparameters. Keep the optimizer type and architecture compatible.
- `batch_order_seed`: permute the order of training microbatches independently
  of the dataset seed.
- `stop_at_step`: stop early without shortening the LR schedule's horizon.
- `keep_checkpoint_steps`: retain the numbered checkpoints needed by later
  branches or measurements. `init_checkpoint_path` still loads weights only.
- `ema_decays`: track parameter EMAs for evaluation, logging
  `val_ema{decay}_loss`. The ordinary training weights are unchanged, and EMA
  state is saved in training checkpoints for resume.
- `warmup_steps`: specify warmup in optimizer updates instead of a fraction.
- `lr_schedule`: also accepts `invsqrt`, `sgdr2000` (a 2,000-update restart
  cycle), and `step750x0.5` (halve the LR after 750 updates, without warmup).
  `min_lr_ratio` sets the SGDR floor; `lr_dip` adds a temporary decay/rewarmup.
- `embedding_init_scale`: multiply the initialized input embedding weights.

Sharpness logging uses FP32 model weights (`precision="mp"` or `"fp32"`) and
requires `wandb_online=True` or a `train(..., metrics_callback=...)` sink. The batch probe requires
one microbatch. The held-out probe uses 64 rows outside the default 600,000-row
training subset and rejects a training subset that overlaps it.

## Provided Checkpoints

Problem 4's `adamw` and `sgdm` aliases read from the existing shared data Volume
`hard-dl-dclm-v1` in `cs312-shared-data`, mounted read-only at:

```text
/root/shared_data/a3_hessian/runs/
```

Each run contains metadata and model/optimizer checkpoints at steps
`3, 15, 61, 153, 305, 763, 1526, 3052, 4578, 6104, 7630, 9375`.
Step 0 is reconstructed from the recorded model seed. You do not need to copy
these files to your personal Volume or modify the shared environment.

Non-Modal users only: set `A3_HESSIAN_RUNS` to a local directory containing the
two provided run directories, then add `--local` to Problem 4 measurement
commands. Training configs also work with `train(config)` on a local GPU; see
[gpu/README.md](../../gpu/README.md).

The [personal-workspace setup](../../README_MODAL_OWN_WORKSPACE.md) downloads
the dataset, not these course checkpoints. Outside the course workspace,
Problem 4 requires checkpoint copies from the staff or checkpoints you train
yourself. The loader also accepts your own run names or paths.

## Checks

The numerical and small training tests use synthetic data on CPU, without
launching Modal jobs or contacting W&B:

```bash
uv run python -m unittest discover -s tests -p 'test_a3_*.py' -v
```
