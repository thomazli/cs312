"""Run all four river-valley comparisons with durable file metrics on Modal."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import modal
from modal_utils import MODAL_ENVIRONMENT, MODAL_MODEL_DIR, VOLUME_MOUNTS, build_image, user_volume
from train import TrainConfig, training_run_name

ROOT = Path(__file__).resolve().parent / 'results' / 'p2'
REMOTE_ROOT = Path('/root/data/a3-p2')
EMAS = (.9, .99, .999)
STEPS = (2350, 4700, 9375)
SCHEDULES = ('wsd0.0', 'linear', 'cos', 'wsd0.2')
BASE = TrainConfig(wandb_online=False, metric_loggers=(), wandb_tags=('a3-river-valley',),
                   run_name_suffix='p2-files-v1')
app = modal.App('a3-p2-river-valley')


def experiments():
    runs = {}
    for schedule in SCHEDULES:
        runs[f'schedule_{schedule}'] = replace(BASE, lr_schedule=schedule, ema_decays=EMAS)
    for label, dip in (
        ('deep_short', (.4, .45, .5, .1)),
        ('shallow_short', (.4, .45, .5, .5)),
        ('deep_long', (.3, .45, .6, .1)),
        ('shallow_long', (.3, .45, .6, .5)),
    ):
        runs[f'dip_{label}'] = replace(BASE, lr_schedule='wsd0.2', lr_dip=dip)
    for schedule in ('invsqrt', 'sgdr2000'):
        runs[f'horizon_{schedule}'] = replace(BASE, lr_schedule=schedule, warmup_steps=94,
                                             min_lr_ratio=.1 if schedule == 'sgdr2000' else 0)
    for steps in STEPS[:-1]:
        for schedule in ('linear', 'cos', 'wsd0.2'):
            runs[f'budget_{steps}_{schedule}'] = replace(BASE, lr_schedule=schedule,
                                                        num_epochs=steps / 9375)
        for lr in (.0015, .006):
            runs[f'budget_{steps}_linear_lr{lr}'] = replace(BASE, lr_schedule='linear',
                num_epochs=steps / 9375, learning_rate=lr)
    return runs


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, gpu='H100',
              max_containers=4, timeout=6 * 60 * 60)
def run_one(label, config):
    from train import train
    folder = REMOTE_ROOT / label
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / 'result.json'
    if result_path.exists():
        return json.loads(result_path.read_text())
    history_path = folder / 'history.jsonl'
    config = replace(config, model_dir=str(MODAL_MODEL_DIR))
    with history_path.open('a', buffering=1) as log:
        def record(row):
            log.write(json.dumps(row) + '\n')
        try:
            train(config, metrics_callback=record)
        finally:
            user_volume.commit()
    # On resume, the newest event for a step/metric supersedes older events.
    history = {}
    for line in history_path.read_text().splitlines():
        row = json.loads(line)
        history.setdefault(row['completed_steps'], {}).update(row)
    rows = [history[step] for step in sorted(history)]
    total = int(config.num_epochs * 9375)
    if not rows or rows[-1]['completed_steps'] != total or 'val_loss' not in rows[-1]:
        raise RuntimeError(f'Incomplete final metrics for {label}')
    result = dict(label=label, run_name=training_run_name(config),
                  config=asdict(config), total_steps=total, history=rows)
    result_path.write_text(json.dumps(result) + '\n')
    user_volume.commit()
    return result


def launch(configs, manifest_name):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / manifest_name
    jobs = json.loads(path.read_text()) if path.exists() else []
    submitted = {job['label'] for job in jobs}
    pending = {label: config for label, config in configs.items()
               if label not in submitted and not (ROOT / f'{label}.json').exists()}
    if not pending:
        return jobs
    with modal.enable_output(), app.run(detach=True, environment_name=MODAL_ENVIRONMENT):
        for label, config in pending.items():
            local_result = ROOT / f'{label}.json'
            if local_result.exists():
                continue
            call = run_one.spawn(label, config)
            jobs.append(dict(label=label, call_id=call.object_id,
                             run_name=training_run_name(config)))
            path.write_text(json.dumps(jobs, indent=2) + '\n')
            print(f'Launched {label}: {call.object_id}', flush=True)
    return jobs


def collect(jobs):
    for job in jobs:
        path = ROOT / f"{job['label']}.json"
        if not path.exists():
            print(f"Waiting for {job['label']}: {job['call_id']}", flush=True)
            result = modal.FunctionCall.from_id(job['call_id']).get()
            path.write_text(json.dumps(result) + '\n')
            print(f"Saved {job['label']}: final loss {result['history'][-1]['val_loss']:.6f}", flush=True)


def fetch_ready():
    """Fetch completed calls without waiting for training or submitting jobs."""
    import asyncio
    import os
    jobs = []
    for filename in ('jobs.json', 'tuning_jobs.json'):
        path = ROOT / filename
        if path.exists():
            jobs.extend(json.loads(path.read_text()))

    async def fetch(job):
        path = ROOT / f"{job['label']}.json"
        if path.exists():
            return True
        try:
            result = await modal.FunctionCall.from_id(job['call_id']).get.aio(timeout=0)
        except TimeoutError:
            return False
        temp = path.with_suffix(f'.{os.getpid()}.tmp')
        temp.write_text(json.dumps(result) + '\n')
        temp.replace(path)
        return True

    async def fetch_all():
        return await asyncio.gather(*(fetch(job) for job in jobs))

    states = asyncio.run(fetch_all())
    print(f'{sum(states)}/{len(jobs)} submitted runs complete.', flush=True)
    if any(states):
        from experiments.a3_optimization.plot_p2 import analyze
        analyze(ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch-only', action='store_true')
    parser.add_argument('--status', action='store_true',
                        help='Fetch completed runs and refresh plots without launching or waiting')
    args = parser.parse_args()
    if args.status:
        fetch_ready()
        return
    runs = experiments()
    # Submit baseline schedules first, followed by the other interventions.
    jobs = launch(runs, 'jobs.json')
    if args.launch_only:
        return
    collect(jobs)
    # Check peak-LR sensitivity for the best central-LR schedule.
    best = min((json.loads((ROOT / f'schedule_{s}.json').read_text()) for s in SCHEDULES),
               key=lambda r: r['history'][-1]['val_loss'])
    tuned = {f"tune_{best['config']['lr_schedule']}_lr{lr}":
             replace(BASE, lr_schedule=best['config']['lr_schedule'], ema_decays=EMAS, learning_rate=lr)
             for lr in (.0015, .006)}
    collect(launch(tuned, 'tuning_jobs.json'))
    from experiments.a3_optimization.plot_p2 import analyze
    analyze(ROOT)


if __name__ == '__main__':
    main()
