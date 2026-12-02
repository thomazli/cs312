"""Run Problem 1 in dependency order, retaining job IDs for resumption.

Configure Modal or set DL_ALCHEMY_MODAL_ENVIRONMENT before running this module.
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import modal

from experiments.a3_optimization.p1_mode_connectivity import (
    BASE, PREFIX_STEPS, BRANCH_STEPS, branch, prefix_for,
)
from train import training_run_name

ROOT = Path(__file__).resolve().parent / "results" / "p1"


def run_recipe(name, base, xs, ys):
    from modal_train import launch_training_jobs
    from experiments.a3_optimization.connectivity import measure_pairs_on_modal

    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "measurements.json"
    if result.exists():
        print(f"Reusing completed measurements: {result}", flush=True)
        return

    def train_stage(stage, configs):
        manifest = folder / f"{stage}_jobs.json"
        if manifest.exists():
            jobs = json.loads(manifest.read_text())
        else:
            jobs = launch_training_jobs(configs, max_parallel_runs=4)
            manifest.write_text(json.dumps(jobs, indent=2) + "\n")
        for job in jobs:
            if not job.get("skipped"):
                print(f"Waiting for {name}/{stage}: {job['modal_call_id']}", flush=True)
                modal.FunctionCall.from_id(job["modal_call_id"]).get()

    if any(xs):
        train_stage("prefix", [prefix_for(base)])
    configs = [branch(x, seed, base) for x in xs for seed in (1, 2)]
    train_stage("branches", configs)
    cells, metadata = [], []
    for x in xs:
        a, b = [training_run_name(branch(x, seed, base)) for seed in (1, 2)]
        for y in ys:
            cells.append(((a, x + y), (b, x + y)))
            metadata.append(dict(recipe=name, x=x, y=y,
                                 learning_rate=base.learning_rate,
                                 batch_size=base.batch_size, schedule=base.lr_schedule))
    rows = measure_pairs_on_modal(cells)
    for row, info in zip(rows, metadata):
        row.update(info)
    result.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Saved {len(rows)} measured pairs to {result}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablations", action="store_true",
                        help="Also compare half LR, double batch, and linear decay on selected cells")
    args = parser.parse_args()
    # Store measurements in files; external telemetry is unnecessary for this sweep.
    base = replace(BASE, wandb_online=False, metric_loggers=())
    run_recipe("baseline", base, PREFIX_STEPS, BRANCH_STEPS)
    if args.ablations:
        for name, changes in (
            ("half_lr", dict(learning_rate=BASE.learning_rate / 2)),
            ("double_batch", dict(batch_size=BASE.batch_size * 2)),
            ("linear_decay", dict(lr_schedule="linear")),
        ):
            # Double-batch coordinates are halved to match baseline token counts.
            xs, ys = ((0, 250, 500), (50, 250)) if name == "double_batch" else ((0, 250, 1000), (100, 500))
            run_recipe(name, replace(base, **changes), xs, ys)
    from experiments.a3_optimization.plot_p1 import analyze
    analyze(ROOT)


if __name__ == "__main__":
    main()
