"""Plot measured Problem 1 losses; never substitutes synthetic measurements."""
import argparse
import csv
import html
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/a3-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/a3-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

THRESHOLD = 0.01


def metrics(row):
    alpha, losses = np.asarray(row["alphas"]), np.asarray(row["interpolation"])
    if not np.isfinite(losses).all() or not np.isfinite(row["ensemble"]):
        raise ValueError("Nonfinite measured loss")
    def at(value):
        indexes = np.flatnonzero(np.isclose(alpha, value))
        if len(indexes) != 1:
            raise ValueError(f"Need exactly one measurement at alpha={value}")
        return float(losses[indexes[0]])
    a, b, midpoint = at(0), at(1), at(.5)
    mean = (a + b) / 2
    return dict(**row, endpoint_a=a, endpoint_b=b, endpoint_mean=mean,
                midpoint=midpoint, barrier=midpoint - mean,
                averaging_works=midpoint - mean <= THRESHOLD,
                ensemble_gain=mean - row["ensemble"],
                ensemble_gain_vs_best=min(a, b) - row["ensemble"],
                sampled_curve_barrier=float(np.max(losses - ((1 - alpha) * a + alpha * b))))


def save(fig, root, name):
    fig.savefig(root / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(root / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def heatmap(ax, rows, key, title, *, norm=None, clim=None, mark=False):
    xs, ys = sorted({r['x'] for r in rows}), sorted({r['y'] for r in rows})
    lookup = {(r['x'], r['y']): r for r in rows}
    if len(lookup) != len(rows) or len(rows) != len(xs) * len(ys):
        raise ValueError("Expected complete grid with unique cells")
    values = np.array([[lookup[x, y][key] for y in ys] for x in xs])
    im = ax.imshow(values, cmap="RdBu_r" if norm else "viridis_r", aspect="auto",
                   norm=norm, **(dict(vmin=clim[0], vmax=clim[1]) if clim else {}))
    ax.set_xticks(range(len(ys)), ys)
    ax.set_yticks(range(len(xs)), xs)
    ax.set(xlabel="Branch updates y", ylabel="Shared-prefix updates x", title=title)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            val = values[i, j]
            red, green, blue, _ = im.cmap(im.norm(val))
            color = "white" if .2126 * red + .7152 * green + .0722 * blue < .5 else "black"
            label = f"{val:.3f}" + ("\n✓" if mark and lookup[x, y]['averaging_works'] else "")
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=9)
    return im


def analyze(root):
    root = Path(root)
    files = sorted(root.glob("*/measurements.json"))
    if not files:
        raise ValueError(f"No measurements found under {root}")
    rows = [metrics(r) for path in files for r in json.loads(path.read_text())]
    baseline = [r for r in rows if r['recipe'] == 'baseline']
    if len(baseline) != 30:
        raise ValueError(f"Expected 30 baseline cells, found {len(baseline)}")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), layout="constrained")
    keys = ["endpoint_a", "endpoint_b", "ensemble", "midpoint"]
    limits = (min(r[k] for r in baseline for k in keys), max(r[k] for r in baseline for k in keys))
    for ax, key, title in zip(axes.flat, keys, ["Endpoint A", "Endpoint B", "Probability ensemble", "Averaged weights"]):
        im = heatmap(ax, baseline, key, title, clim=limits)
    fig.colorbar(im, ax=axes, label="Validation NLL (nats/token); lower is better", shrink=.8)
    fig.suptitle("Problem 1: same evaluation data and color scale", fontsize=15)
    save(fig, root, "loss_grid")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    bs = [r['barrier'] for r in baseline]
    norm = TwoSlopeNorm(vmin=min(min(bs), -.001), vcenter=0, vmax=max(max(bs), .011))
    im = heatmap(axes[0], baseline, "barrier", "Midpoint barrier B; ✓ means B ≤ 0.01", norm=norm, mark=True)
    fig.colorbar(im, ax=axes[0], label="Midpoint loss − mean endpoint loss")
    im = heatmap(axes[1], baseline, "ensemble_gain", "Probability-ensemble gain over mean endpoint")
    fig.colorbar(im, ax=axes[1], label="Mean endpoint loss − ensemble loss")
    save(fig, root, "barrier_grid")

    # Include extremes, near-threshold behavior, and early/late training.
    ordered = sorted(baseline, key=lambda r: r['barrier'])
    picks = [ordered[0], ordered[-1], min(baseline, key=lambda r: abs(r['barrier'] - THRESHOLD))]
    for coord in ((0, 500), (1000, 500), (1000, 25), (0, 25)):
        candidate = next(r for r in baseline if (r['x'], r['y']) == coord)
        if candidate not in picks:
            picks.append(candidate)
    picks = picks[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    for ax, row in zip(axes.flat, picks):
        alphas = np.asarray(row['alphas'])
        ax.plot(alphas, row['interpolation'], 'o-', label="Weight interpolation")
        ax.plot(alphas, (1-alphas)*row['endpoint_a'] + alphas*row['endpoint_b'], '--', color='gray', label="Endpoint chord")
        ax.axhline(row['ensemble'], color='#d26427', ls=':', label="Probability ensemble")
        ax.set(title=f"x={row['x']}, y={row['y']}; B={row['barrier']:+.4f}",
               xlabel="Interpolation α", ylabel="Validation NLL")
        ax.set_xticks(alphas)
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=8)
    for ax in list(axes.flat)[len(picks):]:
        ax.set_visible(False)
    save(fig, root, "interpolation_curves")

    summary = dict(cells=len(baseline), averaging_works=sum(r['averaging_works'] for r in baseline),
                   barrier_min=min(bs), barrier_max=max(bs),
                   mean_ensemble_gain=float(np.mean([r['ensemble_gain'] for r in baseline])),
                   ensemble_beats_best_endpoint=sum(r['ensemble_gain_vs_best'] > 0 for r in baseline),
                   midpoint_beats_ensemble=sum(r['midpoint'] < r['ensemble'] for r in baseline),
                   midpoint_beats_best_endpoint=sum(r['midpoint'] < min(r['endpoint_a'], r['endpoint_b']) for r in baseline),
                   midpoint_passes_but_curve_fails=sum(r['averaging_works'] and r['sampled_curve_barrier'] > THRESHOLD for r in baseline),
                   by_prefix=[], by_branch=[], equal_total_updates=[], ablations=[])
    for key in ('endpoint_mean', 'ensemble', 'midpoint'):
        best = min(baseline, key=lambda r: r[key])
        summary[f'best_{key}'] = dict(x=best['x'], y=best['y'], loss=best[key])
    for field, target in [('x', 'by_prefix'), ('y', 'by_branch')]:
        for value in sorted({r[field] for r in baseline}):
            group = [r for r in baseline if r[field] == value]
            summary[target].append(dict(**{field: value},
                works=sum(r['averaging_works'] for r in group), cells=len(group),
                mean_barrier=float(np.mean([r['barrier'] for r in group])),
                mean_ensemble_gain=float(np.mean([r['ensemble_gain'] for r in group]))))
    for total in sorted({r['x'] + r['y'] for r in baseline}):
        group = sorted((r for r in baseline if r['x'] + r['y'] == total), key=lambda r: r['x'])
        if len(group) > 1:
            summary['equal_total_updates'].append(dict(total_updates=total,
                cells=[dict(x=r['x'], y=r['y'], barrier=r['barrier']) for r in group]))
    lookup = {(r['x'], r['y']): r for r in baseline}
    for row in rows:
        if row['recipe'] == 'baseline':
            continue
        factor = row['batch_size'] / 64
        ref = lookup.get((row['x'] * factor, row['y'] * factor))
        if ref:
            summary['ablations'].append(dict(recipe=row['recipe'], x=row['x'], y=row['y'],
                baseline_x=ref['x'], baseline_y=ref['y'], barrier=row['barrier'],
                baseline_barrier=ref['barrier'], barrier_change=row['barrier'] - ref['barrier'],
                endpoint_loss_change=row['endpoint_mean'] - ref['endpoint_mean']))
    if summary['ablations']:
        recipes = sorted({r['recipe'] for r in summary['ablations']})
        summary['training_choices'] = {}
        for name in recipes:
            group = [r for r in summary['ablations'] if r['recipe'] == name]
            summary['training_choices'][name] = dict(cells=len(group),
                averaging_works=sum(r['barrier'] <= THRESHOLD for r in group),
                baseline_averaging_works=sum(r['baseline_barrier'] <= THRESHOLD for r in group),
                mean_barrier_change=float(np.mean([r['barrier_change'] for r in group])),
                mean_endpoint_loss_change=float(np.mean([r['endpoint_loss_change'] for r in group])))
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
        fig.suptitle('Training choices at matched token budgets: dots = cells; black marks = means')
        for ax, key, title in zip(axes, ['barrier_change', 'endpoint_loss_change'],
                                  ['Change in midpoint barrier', 'Change in mean endpoint loss']):
            groups = [[r[key] for r in summary['ablations'] if r['recipe'] == name] for name in recipes]
            for i, values in enumerate(groups):
                offsets = np.linspace(-.12, .12, len(values))
                ax.scatter(i + offsets, values, s=35, alpha=.8)
                ax.scatter(i, np.mean(values), marker='_', s=350, color='black')
            ax.axhline(0, color='gray', ls='--')
            ax.set_xticks(range(len(recipes)), [r.replace('_', ' ') for r in recipes])
            ax.set(title=title, ylabel='Variant − baseline (matched tokens)')
            ax.grid(axis='y', alpha=.2)
        save(fig, root, 'training_choices')
    columns = ['recipe', 'x', 'y', 'learning_rate', 'batch_size', 'schedule', 'endpoint_a',
               'endpoint_b', 'endpoint_mean', 'ensemble', 'midpoint', 'barrier', 'averaging_works',
               'ensemble_gain', 'ensemble_gain_vs_best', 'sampled_curve_barrier']
    with (root / 'measurements.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    works = summary['averaging_works']
    takeaways = [f"Weight averaging meets B ≤ 0.01 in {works}/30 baseline cells.",
        f"Midpoint barriers range from {min(bs):+.4f} to {max(bs):+.4f} nats/token.",
        f"The ensemble beats the better endpoint in {summary['ensemble_beats_best_endpoint']}/30 cells; "
        f"its mean gain over the mean endpoint is {summary['mean_ensemble_gain']:.4f} nats/token."]
    failures = [f"({r['x']}, {r['y']})" for r in baseline if not r['averaging_works']]
    if failures:
        takeaways.append("Weight-averaging failures (x, y): " + ', '.join(failures) + '.')
    takeaways.append(f"Averaged weights beat the better endpoint in {summary['midpoint_beats_best_endpoint']}/30 cells "
                     f"and the probability ensemble in {summary['midpoint_beats_ensemble']}/30 cells.")
    takeaways.append(f"Of the {works} cells passing the midpoint criterion, "
                     f"{summary['midpoint_passes_but_curve_fails']} exceed the same barrier threshold at another sampled α. "
                     "This checks five points, not the continuous line.")
    matched = next((g for g in summary['equal_total_updates'] if g['total_updates'] == 500), None)
    if matched:
        cells = matched['cells']
        takeaways.append('At the same 500 total updates, ' + '; '.join(
            f"x={r['x']}, y={r['y']} gives B={r['barrier']:+.4f}" for r in cells) +
            '. The shared-history effect is visible even at a fixed training budget.')
    for group in summary['by_prefix']:
        takeaways.append(f"Shared prefix x={group['x']}: {group['works']}/{group['cells']} cells pass; "
                         f"mean barrier {group['mean_barrier']:+.4f}.")
    takeaways.append("Each cell uses one initialization (model seed 42) and one pair of data orders (seeds 1 and 2). "
                     "The five sampled interpolation points do not "
                     "prove the entire line is low-loss, nor does a positive straight-line barrier exclude a curved connection. "
                     "Prefix and branch length also change total training: use the training-choice comparisons at matched tokens.")
    takeaways.append("A probability ensemble's NLL cannot exceed the mean endpoint NLL by convexity; "
                     "beating the better endpoint is a separate empirical comparison. "
                     "Default warmup lasts 93 updates for batch 64, so early cells also probe warmup dynamics.")
    for group in summary['by_prefix']:
        later = [g for g in summary['by_prefix'] if g['x'] >= group['x']]
        if all(g['works'] == g['cells'] for g in later):
            takeaways.insert(1, f"Every tested branch length passes once the shared prefix reaches "
                             f"{group['x']} updates, among the prefix lengths tested here. "
                             "This is consistent with shared training keeping the branches in a region where averaging works.")
            break
    for name in sorted({r['recipe'] for r in summary['ablations']}):
        group = [r for r in summary['ablations'] if r['recipe'] == name]
        aggregate = summary['training_choices'][name]
        takeaways.append(f"{name.replace('_', ' ')}: mean barrier change "
                         f"{np.mean([r['barrier_change'] for r in group]):+.4f}; mean endpoint-loss change "
                         f"{np.mean([r['endpoint_loss_change'] for r in group]):+.4f} at matched tokens. "
                         f"{aggregate['averaging_works']}/{len(group)} cells pass, versus "
                         f"{aggregate['baseline_averaging_works']}/{len(group)} matched baseline cells.")
        if all(r['endpoint_loss_change'] > 0 for r in group):
            takeaways.append(f"For {name.replace('_', ' ')}, endpoint loss is worse in every matched cell. "
                             "A smaller barrier alone therefore does not establish a better training recipe.")
    (root / 'takeaways.txt').write_text('\n'.join(takeaways) + '\n')
    images = ['loss_grid', 'barrier_grid', 'interpolation_curves']
    if summary['ablations']:
        images.append('training_choices')
    table = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(r[c])) if c in ("recipe", "x", "y", "averaging_works") else f"{r[c]:.5f}"}</td>'
                    for c in ['recipe', 'x', 'y', 'endpoint_a', 'endpoint_b', 'ensemble', 'midpoint', 'barrier', 'averaging_works']) + '</tr>' for r in rows)
    report = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Problem 1: Mode Connectivity</title>'
        '<style>body{font:16px/1.6 system-ui;max-width:1300px;margin:32px auto;padding:0 24px;color:#182638}'
        'img{width:100%}table{border-collapse:collapse;font-size:13px}td,th{padding:5px 12px;border-bottom:1px solid #ddd}</style>'
        '<h1>Problem 1: Mode connectivity</h1><p>Depth-8 transformer; AdamW; baseline peak LR 0.003; '
        'batch size 64; constant LR after the default warmup. Checkpoints fork both model and optimizer state. '
        'Branches use order seeds 1 and 2. All losses use the same 1,000-sequence validation set.</p><ul>'
        + ''.join(f'<li>{html.escape(t)}</li>' for t in takeaways) + '</ul>'
        + ''.join(f'<img src="{name}.png" alt="{name.replace("_", " ")}">' for name in images)
        + '<p>Batch-size comparisons halve update coordinates to match tokens. They also change the warmup in updates '
        'under the default fractional warmup. The linear schedule uses the full 9,375-update horizon, so its decay '
        'is modest in these early checkpoints.</p><h2>Further experiments</h2><p>Repeat cells near the averaging boundary '
        'with more model and order seeds. Tune LR separately for each batch size, then compare barriers at both matched '
        'tokens and, separately, similar endpoint loss to distinguish connectivity from slower learning. Control warmup in tokens, '
        'test a stronger decay within the measured horizon, and extend branch lengths beyond 500 updates to check '
        'whether the apparent protection from a long shared prefix persists.</p>'
        '<p><a href="measurements.csv">All measurements (CSV)</a> · <a href="summary.json">Summary (JSON)</a></p>'
        '<table><tr><th>Recipe</th><th>x</th><th>y</th><th>Endpoint A</th><th>Endpoint B</th><th>Ensemble</th>'
        '<th>Midpoint</th><th>Barrier</th><th>B ≤ 0.01</th></tr>' + table + '</table></html>')
    (root / 'report.html').write_text(report)
    print('\n'.join(takeaways))
    print(f"Report: {root / 'report.html'}", flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent / 'results' / 'p1')
    analyze(parser.parse_args().root)
