"""Render measured river-valley curves, EMA regret, dips, and budget comparisons."""
import argparse
import csv
import html
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/a3-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/a3-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TOKENS_PER_STEP = 64 * 1024
SCHEDULES = ('wsd0.0', 'linear', 'cos', 'wsd0.2')
EMAS = (.9, .99, .999)
STEPS = (2350, 4700, 9375)


def curve(run, key):
    return {r['completed_steps']: r[key] for r in run['history'] if key in r}


def final(run, key='val_loss'):
    values = curve(run, key)
    return values[max(values)]


def xy(values):
    steps = sorted(values)
    return np.array(steps) * TOKENS_PER_STEP / 1e6, np.array([values[s] for s in steps])


def regret(run, reference, key='val_loss'):
    values, ref = curve(run, key), curve(reference, 'val_loss')
    return {s: values[s] - ref[s] for s in sorted(values.keys() & ref.keys())}


def save(fig, root, name):
    for ext in ('png', 'pdf'):
        fig.savefig(root / f'{name}.{ext}', dpi=170, bbox_inches='tight')
    plt.close(fig)


def analyze(root):
    root = Path(root)
    runs = {}
    for path in root.glob('*.json'):
        value = json.loads(path.read_text())
        if isinstance(value, dict) and 'history' in value and 'config' in value:
            runs[value['label']] = value
    if not runs:
        raise ValueError('No completed experiment files')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .2})
    baseline = [runs[f'schedule_{s}'] for s in SCHEDULES if f'schedule_{s}' in runs]
    candidates = baseline + [r for k, r in runs.items() if k.startswith('tune_')]
    reference = min(candidates, key=final) if candidates else None
    summary = dict(completed_runs=len(runs), reference=None, schedules=[], ema=[], dips=[], budgets=[])
    images, takeaways = [], []
    if reference:
        summary['reference'] = dict(label=reference['label'], loss=final(reference), config=reference['config'])
        takeaways.append(f"Best measured full-budget raw model: {reference['label']}, "
                         f"validation loss {final(reference):.5f} at 614.4M tokens.")
        fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
        for run in candidates:
            label = f"{run['config']['lr_schedule']}; LR {run['config']['learning_rate']:g}"
            style = '--' if run['label'].startswith('tune_') else '-'
            lr = curve(run, 'learning_rate_applied')
            axes[0].plot(*xy(dict(list(lr.items())[::10])), ls=style, label=label)
            train = curve(run, 'train_loss')
            steps = sorted(train)
            # Nonoverlapping 100-update averages retain the full training trajectory.
            means = {steps[min(i+99, len(steps)-1)]: np.mean([train[s] for s in steps[i:i+100]])
                     for i in range(0, len(steps), 100)}
            axes[1].plot(*xy(means), ls=style, label=label)
            axes[2].plot(*xy(curve(run, 'val_loss')), ls=style, label=label)
            summary['schedules'].append(dict(label=run['label'], schedule=run['config']['lr_schedule'],
                peak_lr=run['config']['learning_rate'], final_loss=final(run),
                regret=final(run)-final(reference)))
        for ax, ylabel, title in zip(axes, ['Applied learning rate', 'Training NLL', 'Validation NLL'],
                                     ['Learning rate', 'Training loss (100-update averages)', 'Validation loss']):
            ax.set(xlabel='Training tokens (millions)', ylabel=ylabel, title=title)
        axes[2].legend(fontsize=7)
        save(fig, root, 'schedules'); images.append('schedules')

    if baseline and reference:
        for is_regret in (False, True):
            fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout='constrained')
            for ax, run in zip(axes.flat, baseline):
                for key, label in [('val_loss', 'Raw')] + [(f'val_ema{d:g}_loss', f'EMA β={d:g}') for d in EMAS]:
                    values = regret(run, reference, key) if is_regret else curve(run, key)
                    ax.plot(*xy(values), label=label)
                if is_regret:
                    ax.axhline(0, color='black', lw=.8)
                ax.set(title=run['config']['lr_schedule'], xlabel='Training tokens (millions)',
                       ylabel='Regret vs best final raw run' if is_regret else 'Validation NLL')
                ax.legend(fontsize=8)
            for ax in list(axes.flat)[len(baseline):]:
                ax.set_visible(False)
            name = 'ema_regret' if is_regret else 'ema_loss'
            save(fig, root, name); images.append(name)
        for run in baseline:
            options = {f'{d:g}': final(run, f'val_ema{d:g}_loss') for d in EMAS}
            decay = min(options, key=options.get)
            summary['ema'].append(dict(schedule=run['config']['lr_schedule'], raw_loss=final(run),
                ema_losses=options, best_decay=decay, best_ema_loss=options[decay],
                best_ema_regret=options[decay]-final(reference), ema_gain=final(run)-options[decay]))
        raw_gap = max(r['raw_loss'] for r in summary['ema']) - min(r['raw_loss'] for r in summary['ema'])
        ema_gap = max(r['best_ema_loss'] for r in summary['ema']) - min(r['best_ema_loss'] for r in summary['ema'])
        summary.update(raw_schedule_spread=raw_gap, best_ema_schedule_spread=ema_gap)
        takeaways.append(f'Across {len(baseline)} completed central-LR schedules, final raw-loss spread is {raw_gap:.5f}; '
                         f'after selecting the best tested EMA per schedule it is {ema_gap:.5f}. '
                         'EMA selection uses these validation results and is not an independent test.')

    control = runs.get('schedule_wsd0.2')
    dips = [r for k, r in runs.items() if k.startswith('dip_')]
    if control and dips:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout='constrained')
        axes[0].plot(*xy(curve(control, 'learning_rate_applied')), color='black', label='Control')
        for run in dips:
            label = run['label'].removeprefix('dip_').replace('_', ' ')
            axes[0].plot(*xy(dict(list(curve(run, 'learning_rate_applied').items())[::10])), label=label)
            values = regret(run, control)
            axes[1].plot(*xy(values), label=label)
            start, bottom, end, scale = run['config']['lr_dip']
            end_step = end * run['total_steps']
            after = min(s for s in values if s >= end_step)
            during = {s:v for s,v in values.items() if start*run['total_steps'] <= s <= end_step}
            data = dict(label=run['label'], depth_scale=scale, start=start, bottom=bottom, end=end,
                min_intervention_regret=min(during.values()),
                measured_rewarm_step=after, regret_after_rewarm=values[after], final_regret=values[max(values)])
            summary['dips'].append(data)
            takeaways.append(f"{label}: best regret during the intervention {data['min_intervention_regret']:+.5f}; "
                             f"first measured regret after rewarm {data['regret_after_rewarm']:+.5f}; "
                             f"final regret {data['final_regret']:+.5f} versus the same-cooldown control.")
        axes[1].axhline(0, color='black', lw=.8)
        axes[0].set(title='Temporary dips and identical final cooldown', ylabel='Applied learning rate')
        axes[1].set(title='Regret relative to wsd0.2 control', ylabel='Validation-loss difference')
        for ax in axes:
            ax.set_xlabel('Training tokens (millions)'); ax.legend(fontsize=8)
        save(fig, root, 'rewarm'); images.append('rewarm')

    horizons = [runs[k] for k in ('horizon_invsqrt', 'horizon_sgdr2000') if k in runs]
    if horizons:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
        refs = []
        for steps in STEPS:
            options = [r for r in runs.values() if r['total_steps'] == steps and
                       (r['label'].startswith('budget_') or r['label'].startswith('schedule_') or r['label'].startswith('tune_'))]
            if options:
                best = min(options, key=final)
                refs.append(dict(steps=steps, loss=final(best), label=best['label']))
        summary['budget_references'] = refs
        for run in horizons:
            vals = curve(run, 'val_loss')
            matched = [ref for ref in refs if ref['steps'] in vals]
            xs = [ref['steps']*TOKENS_PER_STEP/1e6 for ref in matched]
            losses = [vals[ref['steps']] for ref in matched]
            regrets = [value-ref['loss'] for value,ref in zip(losses,matched)]
            label = run['config']['lr_schedule']
            axes[0].plot(xs, losses, 'o-', label=label)
            axes[1].plot(xs, regrets, 'o-', label=label)
            axes[2].plot(*xy(dict(list(curve(run, 'learning_rate_applied').items())[::10])), label=label)
            for ref, value, difference in zip(matched, losses, regrets):
                summary['budgets'].append(dict(schedule=label, steps=ref['steps'], tokens=ref['steps']*TOKENS_PER_STEP,
                    loss=value, reference=ref['label'], reference_loss=ref['loss'], regret=difference))
        axes[0].plot([r['steps']*TOKENS_PER_STEP/1e6 for r in refs], [r['loss'] for r in refs],
                     's--', color='black', label='Best tested budget-specific reference')
        axes[1].axhline(0, color='black', lw=.8)
        for ax, ylabel, title in zip(axes, ['Validation NLL', 'Regret', 'Applied learning rate'],
                                     ['Performance at stopping budgets', 'Cost of a fixed horizon-free schedule', 'Fixed schedules; no added cooldown']):
            ax.set(xlabel='Training tokens (millions)', ylabel=ylabel, title=title); ax.legend(fontsize=7)
        save(fig, root, 'horizon_free'); images.append('horizon_free')
        for schedule in {r['schedule'] for r in summary['budgets']}:
            group = sorted((r for r in summary['budgets'] if r['schedule']==schedule), key=lambda r:r['steps'])
            takeaways.append(schedule + ' regrets at ' + ', '.join(f"{r['tokens']/1e6:.1f}M" for r in group) +
                             ' tokens: ' + ', '.join(f"{r['regret']:+.5f}" for r in group) + '.')

    final_rows = []
    for label, run in sorted(runs.items()):
        config = run['config']
        row = dict(label=label, schedule=config['lr_schedule'], peak_lr=config['learning_rate'],
            steps=run['total_steps'], tokens=run['total_steps']*TOKENS_PER_STEP, final_loss=final(run))
        for decay in EMAS:
            row[f'ema_{decay}'] = final(run, f'val_ema{decay:g}_loss') if config['ema_decays'] else ''
        final_rows.append(row)
    summary['runs'] = final_rows
    (root/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    with (root/'final_results.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(final_rows[0])); writer.writeheader(); writer.writerows(final_rows)
    takeaways.append('One initialization and one data seed per configuration; differences have no replicate-based '
                     'uncertainty estimates. Budget references are the best tested recipes, not proven optima. '
                     'Peak-LR sensitivity is checked for the best central-LR full-budget schedule and for linear short-budget references.')
    (root/'takeaways.txt').write_text('\n'.join(takeaways)+'\n')
    table=''.join(f"<tr><td>{html.escape(r['label'])}</td><td>{r['peak_lr']:g}</td><td>{r['tokens']/1e6:.1f}M</td>"
                  f"<td>{r['final_loss']:.6f}</td></tr>" for r in final_rows)
    report = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Problem 2: River-valley dynamics</title>'
        '<style>body{font:16px/1.6 system-ui;max-width:1350px;margin:32px auto;padding:0 24px;color:#182638}'
        'img{width:100%}table{border-collapse:collapse}td,th{padding:5px 15px;border-bottom:1px solid #ddd}</style>'
        '<h1>Problem 2: River-valley dynamics</h1>'
        + ('<p><b>Preliminary: the sweep is still running. Only completed experiments are shown; '
           'rankings and regret references can change.</b></p>' if len(runs) < 22 else '')
        + f'<p>{len(runs)}/22 experiments complete. '
        'Depth-8 transformer, AdamW, batch size 64, default data and initialization seeds 42; full budget 614.4M tokens. '
        'Only schedules, LR sensitivity checks, evaluation-only EMAs, and stopping budgets vary. '
        'wsd0.0 is constant after warmup; wsd0.2 keeps a plateau then decays over the final 20%; cos is cosine decay. '
        'EMA β = 0.9, 0.99, 0.999 correspond to approximate averaging windows of 10, 100, and 1,000 updates. '
        'Training curves average 100 updates; validation curves show actual evaluations.</p>'
        '<p>Regret is model loss minus reference loss at the same token count. Parts (a)/(b) use the raw run with '
        'the best final loss as reference, including its earlier checkpoints. Part (c) uses the unmodified wsd0.2 '
        'control. Part (d) uses the best tested reference separately at each budget.</p><ul>'
        + ''.join(f'<li>{html.escape(t)}</li>' for t in takeaways)+'</ul>'
        + ''.join(f'<img src="{name}.png" alt="{name.replace("_"," ")}">' for name in images)
        + '<p>Horizon-free runs use 94 warmup updates; SGDR uses 2,000-update cycles and LR bounds 0.0003–0.003. '
        'Their settings are fixed across stopping budgets, without a final-budget cooldown. Budget references keep '
        'the same 600,000-row training distribution and shorten the schedule horizon using fractional epochs. '
        'Short references use default fractional warmup; horizon-free warmup stays fixed, as prescribed.</p>'
        '<p><a href="final_results.csv">Final results CSV</a> · <a href="summary.json">Detailed summary JSON</a> · '
        '<a href="tests.json">Trainer checks</a></p><table><tr><th>Experiment</th><th>Peak LR</th><th>Budget</th>'
        '<th>Final validation loss</th></tr>'+table+'</table></html>')
    (root/'report.html').write_text(report)
    print('\n'.join(takeaways)); print(f"Report: {root/'report.html'}", flush=True)
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent/'results'/'p2')
    analyze(parser.parse_args().root)
