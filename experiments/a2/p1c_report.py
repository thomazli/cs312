"""Wait for the exact P1(c) jobs and publish their analysis on a CPU Modal worker."""
import argparse
import csv
import html
import json
import math
import os
from pathlib import Path
import tempfile
import time
import uuid


def analyze(records, predictions, output):
    """Render completed measurements; fit the target's three grid points only."""
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'a2-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    grid = sorted((r for r in records if r['role'] == 'Target grid'), key=lambda r: r['lr'])
    if len(grid) != 3 or len(records) != 5:
        raise ValueError('Need all five completed runs and exactly three target-grid runs')
    best_grid = min(grid, key=lambda r: r['loss'])
    best_all = min(records, key=lambda r: r['loss'])
    coeff = np.polyfit(np.log([r['lr'] / .003 for r in grid]), [r['loss'] for r in grid], 2)
    optimum = float(.003 * np.exp(-coeff[1] / (2 * coeff[0]))) if coeff[0] > 0 else None
    bounded = optimum is not None and grid[0]['lr'] <= optimum <= grid[-1]['lr']
    if not bounded:
        optimum = None
    for row in records:
        row['loss_gap_to_best_grid'] = row['loss'] - best_grid['loss']

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .2})
    colors = ['#27836c', '#7055a1', '#ba7520', '#2463a6', '#c65d21']
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for row, color in zip(records, colors):
        history = row['history']
        label = f"{row['role']}: {row['lr']:.6f}"
        axes[0].plot([h['tokens'] / 1e9 for h in history], [h['loss'] for h in history],
                     color=color, label=label)
        axes[1].scatter(row['lr'], row['loss'], color=color, s=75,
                        marker='o' if row['role'] == 'Target grid' else 'D', zorder=4)
    xs = np.geomspace(grid[0]['lr'], grid[-1]['lr'], 200)
    axes[1].plot(xs, np.polyval(coeff, np.log(xs / .003)), color='#777777',
                 label='Quadratic from three grid runs')
    if optimum is not None:
        axes[1].axvline(optimum, color='#555555', ls='--', label=f'Fitted optimum: {optimum:.6f}')
    axes[0].set(xlabel='Tokens processed (billions)', ylabel='Validation loss', title='Learning curves')
    axes[0].legend(fontsize=7)
    axes[1].set(xscale='log', xlabel='Peak learning rate (log scale)', ylabel='Final validation loss',
                title='Measured target losses and grid-only fit')
    axes[1].set_xticks([.0015, .003, .006], ['.0015', '.003', '.006'])
    axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1].legend(fontsize=8)
    predicted = [r for r in records if r['role'] != 'Target grid']
    axes[2].bar([r['role'] for r in predicted], [r['loss_gap_to_best_grid'] for r in predicted],
                color=colors[-2:])
    axes[2].axhline(0, color='#555555', lw=1)
    axes[2].set(ylabel='Measured loss − best grid loss', title='Prediction penalty (negative is better)')
    for i, row in enumerate(predicted):
        value = row['loss_gap_to_best_grid']
        axes[2].annotate(f'{value:+.6f}', (i, value), xytext=(0, 6 if value >= 0 else -14),
                         textcoords='offset points', ha='center')
    axes[2].margins(y=.3)
    fig.suptitle('P1(c) · 4.9152B tokens · AdamW · WD 0.1 · linear decay', fontsize=16)
    fig.tight_layout(rect=(0, .03, 1, .93))
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'p1c_results.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    source = predictions['source_optima']
    ax.scatter([r['tokens'] / 1e9 for r in source], [r['optimal_lr'] for r in source],
               color='#555555', label='Fitted source optima')
    for key, color, label in [('all_six', colors[-2], 'All six budgets'),
                              ('larger_three', colors[-1], 'Larger three budgets')]:
        law = predictions['predictions'][key]
        start = source[0 if key == 'all_six' else 3]['tokens'] / 1e9
        xs = np.geomspace(start, source[-1]['tokens'] / 1e9, 100)
        ax.plot(xs, law['lr_at_1B'] * xs ** law['exponent'], color=color, label=label)
        xs = np.geomspace(source[-1]['tokens'] / 1e9, 4.9152, 100)
        ax.plot(xs, law['lr_at_1B'] * xs ** law['exponent'], color=color, ls='--')
        ax.scatter([4.9152], [law['predicted_lr']], marker='D', color=color, s=70)
    if optimum is not None:
        ax.scatter([4.9152], [optimum], marker='*', color='black', s=180, label='Fitted target optimum')
    ax.set(xscale='log', yscale='log', xlabel='Training tokens (billions)',
           ylabel='Optimal peak LR', title='Which source-budget fit extrapolates better?')
    ax.legend()
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'p1c_scaling.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)

    winner = min(predicted, key=lambda r: r['loss'])
    loser = max(predicted, key=lambda r: r['loss'])
    difference = loser['loss'] - winner['loss']
    comparison = (f"The {winner['role'].lower()} prediction has the lower measured loss by {difference:.6f}."
                  if difference > 0 else 'The two predictions have equal measured loss.')
    evidence = (f"Including the three smaller source budgets {'improved' if winner['role'] == 'All six' else 'worsened'} "
                f"the measured target loss by {difference:.6f}. "
                f"The pre-run expectation that the larger-three fit would perform better was "
                f"{'supported' if winner['role'] == 'Larger three' else 'not supported'} in this comparison. "
                if difference > 0 else 'Neither fit improved measured loss over the other. ')
    discussion = evidence + (
        'The larger-three fit follows the recent decreasing LR trend; the all-six fit averages over the earlier '
        'increasing trend. This is a bias-variance tradeoff: more source budgets constrain the fit, but may mix '
        'different scaling regimes; three recent budgets capture local behavior with fewer observations. '
        'One seed per configuration cannot establish statistical significance or a universal scaling rule. '
        'A large LR prediction error can still have a small loss penalty if the loss curve is flat near its minimum.'
    )
    summary = dict(target_tokens=predictions['target_tokens'], fitted_target_optimal_lr=optimum,
                   target_fit_status='interior convex minimum' if bounded else 'no supported interior minimum',
                   best_grid_lr=best_grid['lr'], best_grid_loss=best_grid['loss'],
                   best_measured_lr=best_all['lr'], best_measured_loss=best_all['loss'],
                   comparison=comparison, interpretation=discussion,
                   runs=[{k: v for k, v in r.items() if k != 'history'} for r in records])
    (output / 'results.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (output / 'results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['role', 'lr', 'loss', 'loss_gap_to_best_grid', 'url'])
        writer.writeheader()
        writer.writerows({k: r[k] for k in writer.fieldnames} for r in records)
    table = ''.join(f"<tr><td>{html.escape(r['role'])}</td><td>{r['lr']:.8f}</td>"
                    f"<td>{r['loss']:.6f}</td><td>{r['loss_gap_to_best_grid']:+.6f}</td>"
                    f"<td><a href='{html.escape(r['url'], quote=True)}'>Run</a></td></tr>" for r in records)
    fit_text = f'{optimum:.8f}' if optimum is not None else 'not supported by this grid'
    report = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>P1(c) results</title>
<style>body{{font:17px/1.6 system-ui;max-width:1200px;margin:40px auto;padding:0 24px;color:#172433}}
img{{width:100%}}td,th{{padding:8px 18px;text-align:left;border-bottom:1px solid #ddd}}table{{border-collapse:collapse}}</style>
<h1>P1(c): predicting LR at 4.9152B tokens</h1><p>{comparison}</p>
<p>Best sampled target-grid LR: <b>{best_grid['lr']:g}</b>, loss {best_grid['loss']:.6f}.
Fitted target optimum: <b>{fit_text}</b>. The optimum uses only the three grid points;
the two predictions are evaluated using their independently measured losses.</p>
<table><tr><th>Recipe</th><th>Peak LR</th><th>Final loss</th><th>Gap to best grid</th><th>W&amp;B</th></tr>{table}</table>
<p>Positive gaps mean worse loss than the best sampled grid LR; negative gaps mean better loss.</p>
<img src="p1c_results.png" alt="Learning curves, target LR sweep, and prediction loss gaps">
<img src="p1c_scaling.png" alt="Two source scaling laws and the fitted target optimum">
<h2>Interpretation</h2><p>{discussion}</p><p>The target quadratic has only three points and no residual
degrees of freedom. Its minimum is an interpolation estimate, not an additional training run.</p></html>'''
    (output / 'report.html').write_text(report)
    return summary


def collect_records(manifest):
    import wandb
    from train import training_run_name
    from experiments.a2.p1_learning_rate import runs
    configs = runs(manifest['predicted_lrs'])
    api = wandb.Api(timeout=60)
    records = []
    for job, config in zip(manifest['jobs'], configs):
        state_path = Path('/root/data/ckpts') / training_run_name(config) / 'run_state.json'
        state = json.loads(state_path.read_text())
        run = api.run(f"{state['wandb_entity']}/{state['wandb_project']}/{state['wandb_run_id']}")
        history = sorted((dict(step=int(h['optimizer_step']), loss=float(h['val_loss']),
                               tokens=(int(h['optimizer_step']) + 1) * 64 * 1024)
                          for h in run.scan_history(keys=['optimizer_step', 'val_loss'])),
                         key=lambda h: h['step'])
        expected_steps = manifest['target_tokens'] // (64 * 1024)
        if run.state != 'finished' or not history or history[-1]['step'] != expected_steps - 1:
            raise RuntimeError(f'Final metrics not yet synced for {run.url}: {run.state}')
        if not all(math.isfinite(h['loss']) for h in history):
            raise ValueError(f'Nonfinite validation loss in {run.url}')
        role = 'Target grid' if job['job_index'] < 3 else ('All six' if job['job_index'] == 3 else 'Larger three')
        records.append(dict(role=role, lr=job['learning_rate'], loss=history[-1]['loss'],
                            history=history, url=run.url))
    return records


def wait_and_report(manifest, predictions, report_id):
    import modal
    import wandb
    from modal_utils import user_volume, WANDB_ENTITY, WANDB_PROJECT
    output = Path('/root/data/a2-reports') / report_id
    output.mkdir(parents=True, exist_ok=True)
    run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, id=report_id,
                     name='P1c results and explanation', job_type='analysis',
                     tags=['a2-p1-D4915m', 'p1c-analysis'], dir='/tmp',
                     config={'target_tokens': manifest['target_tokens'], 'predictions': predictions})
    try:
        completed = set()
        while len(completed) < len(manifest['jobs']):
            for job in manifest['jobs']:
                call_id = job['modal_call_id']
                if call_id in completed:
                    continue
                try:
                    modal.FunctionCall.from_id(call_id).get(timeout=0)
                except TimeoutError:
                    continue
                completed.add(call_id)
            status = {'state': 'waiting', 'completed_jobs': len(completed), 'total_jobs': 5}
            (output / 'status.json').write_text(json.dumps(status) + '\n')
            user_volume.commit()
            run.summary.update(status)
            print(f"Completed {len(completed)}/5 training jobs", flush=True)
            if len(completed) < 5:
                time.sleep(60)
        user_volume.reload()
        # Allow W&B's final history/state to become visible after training returns.
        for attempt in range(10):
            try:
                records = collect_records(manifest)
                break
            except (RuntimeError, wandb.errors.CommError):
                if attempt == 9:
                    raise
                time.sleep(30)
        summary = analyze(records, predictions, output)
        (output / 'measurements.json').write_text(json.dumps(records, indent=2) + '\n')
        (output / 'predictions.json').write_text(json.dumps(predictions, indent=2) + '\n')
        run.log({'target_results': wandb.Image(str(output / 'p1c_results.png')),
                 'scaling_comparison': wandb.Image(str(output / 'p1c_scaling.png')),
                 'measured_results': wandb.Table(columns=['recipe', 'lr', 'loss', 'gap_to_best_grid'],
                     data=[[r['role'], r['lr'], r['loss'], r['loss_gap_to_best_grid']] for r in records])})
        run.summary.update({k: v for k, v in summary.items() if k != 'runs'})
        artifact = wandb.Artifact(f'p1c-report-{report_id}', type='analysis')
        artifact.add_dir(str(output))
        run.log_artifact(artifact).wait()
        status = {'state': 'complete', 'completed_jobs': 5, 'report_url': run.url}
        (output / 'status.json').write_text(json.dumps(status) + '\n')
        run.summary.update(status)
        user_volume.commit()
        run.finish()
        return status
    except Exception as error:
        status = {'state': 'failed', 'error': f'{type(error).__name__}: {error}'}
        (output / 'status.json').write_text(json.dumps(status) + '\n')
        user_volume.commit()
        run.summary.update(status)
        run.finish(exit_code=1)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('output/a2/p1c_jobs.json'))
    parser.add_argument('--predictions', type=Path, default=Path('output/a2/p1c_predictions.json'))
    parser.add_argument('--receipt', type=Path, default=Path('output/a2/p1c_report_job.json'))
    args = parser.parse_args()
    if args.receipt.exists():
        raise SystemExit(f'A report job is already recorded in {args.receipt}; inspect it before relaunching.')
    import modal
    from modal_utils import (build_image, user_volume, secrets, MODAL_ENVIRONMENT,
                             WANDB_ENTITY, WANDB_PROJECT, VOLUME_NAME)
    report_id = uuid.uuid4().hex[:8]
    report_app = modal.App('a2-p1c-report')
    worker = report_app.function(image=build_image(), volumes={'/root/data': user_volume},
        secrets=secrets(include_wandb=True), cpu=.125, memory=2048,
        timeout=24 * 60 * 60, retries=0, max_containers=1)(wait_and_report)
    with modal.enable_output(), report_app.run(detach=True, environment_name=MODAL_ENVIRONMENT):
        call = worker.spawn(json.loads(args.manifest.read_text()),
                            json.loads(args.predictions.read_text()), report_id)
        receipt = {'modal_call_id': call.object_id, 'report_id': report_id,
                   'report_url': f'https://wandb.ai/{WANDB_ENTITY}/{WANDB_PROJECT}/runs/{report_id}',
                   'volume': VOLUME_NAME, 'remote_path': f'/a2-reports/{report_id}',
                   'environment': MODAL_ENVIRONMENT}
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
