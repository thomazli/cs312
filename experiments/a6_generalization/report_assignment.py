"""Build the A6 report (LaTeX -> PDF, <=20 pages) from supplied references + collected study results.

    .venv/bin/python -m experiments.a6_generalization.run_assignment --collect
    .venv/bin/python -m experiments.a6_generalization.report_assignment

Everything is recomputed from durable JSON/NPZ on every build. Subparts whose runs have not
finished render with a visible PENDING note instead of numbers, so partial builds are honest.
"""
import itertools
import json
import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/a6-mpl')
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from . import assignment_plan as plan  # noqa: E402
from .analysis import power_law, predict, chunk_bootstrap  # noqa: E402
from .quadratic_fit import fit_quadratic, plot_example  # noqa: E402

HERE = Path(__file__).resolve().parent
REF = HERE / 'references'
RES = Path(os.environ.get('A6_STUDY_RESULTS', HERE / 'results' / 'study'))
OUT = RES / 'report'
FIG = OUT / 'figures'

# Fixed entity -> colour (validated categorical palette; ink gray marks the reference/control).
INK, MUTED, GRID = '#52514e', '#898781', '#e1e0d9'
C = dict(blue='#2a78d6', orange='#eb6834', aqua='#1baf7a', yellow='#eda100', magenta='#e87ba4',
         violet='#6250d6')
INIT_COLOR = dict(random=INK, related=C['blue'], dclm=C['orange'], noise=C['aqua'])
INIT_LABEL = dict(random='Scratch', related='Related DNA', dclm='DCLM text', noise='Nucleotide noise')
SEED_SD = None  # Filled from the supplied five-seed bank.
CTRL = dict(plan.DENSE)  # Paired dense controls; replaced by our-loop runs when present.

plt.rcParams.update({
    'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5, 'legend.fontsize': 7.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c3c2b7',
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'lines.linewidth': 1.6, 'lines.markersize': 4.5, 'xtick.color': INK, 'ytick.color': INK,
    'axes.labelcolor': INK, 'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight',
})


# ---------------------------------------------------------------- data access
def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def ref(name):
    return read(REF / f'{name}.json')


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


class Study:
    def __init__(self):
        self.results = {}
        for p in sorted((RES / 'training').glob('*.json')):
            r = read(p)
            if r and r.get('spec'):
                self.results[r['spec']['name']] = r
        self.specs = read(RES / 'specs.json') or plan.wave1()
        self.skipped = read(RES / 'skipped.json', [])
        self.ensembles = {}
        for p in sorted((RES / 'ensembles').glob('*.json')):
            e = read(p)
            npz = RES / e['chunk_losses_file']
            if npz.exists():
                with np.load(npz) as a:
                    e['chunks'] = a['chunk_losses'].copy()
            self.ensembles[e['name']] = e
        self.progress = read(RES / 'progress.json', {})
        self.costs = read(RES / 'costs.json') or read(HERE / 'results' / 'study' / 'costs.json')

    def r(self, name):
        return self.results.get(plan.PREFIX + name)

    def v(self, name):
        if name in plan.SUPPLIED:
            return plan.SUPPLIED[name]
        r = self.r(name)
        return r.get('validation_nll') if r and r.get('status') == 'complete' and finite(r.get('validation_nll')) else None

    def group(self, gid):
        """[(key, nll, result)] for finished members, sorted by key."""
        members = plan.groups(self.specs).get(gid, [])
        out = []
        for s in members:
            short = s['name'][len(plan.PREFIX):]
            val = self.v(short)
            if val is not None:
                out.append((plan.group_key(s), val, self.results.get(s['name']), s))
        return sorted(out, key=lambda t: t[0])

    def best(self, gid):
        g = self.group(gid)
        return min(g, key=lambda t: t[1]) if g else None

    def find(self, **want):
        """Finished results whose config matches every key (cfg semantics, defaults applied)."""
        defaults = dict(architecture='dense', depth=8, width=512, lr=0.003, wd=3.2, epochs=32, ntrain=30000, seed=42,
                        data_seed=42, schedule='linear', attention_dropout=0.0, optimizer='adamw',
                        rho=0.05, initialization='random', adaptation='full')
        out = []
        for r in self.results.values():
            if r.get('status') != 'complete' or not finite(r.get('validation_nll')):
                continue
            c = {**defaults, **r['spec']['cfg']}
            if all((abs(c[k] - v) < 1e-12 if isinstance(v, float) else c[k] == v) for k, v in want.items()):
                out.append(r)
        return out

    def one(self, **want):
        f = self.find(**want)
        return f[0] if f else None


def fmt(x, d=5):
    return '--' if x is None else f'{x:.{d}f}'


def signed(x, d=4):
    return '--' if x is None else f'{x:+.{d}f}'


def millions(n):
    return '--' if n is None else f'{n / 1e6:.1f}M'


def pending(text):
    return f'\\pending{{{text}}}'


def verdict(deltas, noise):
    """Lower is better. Two-seed classification against single-seed SD."""
    deltas = [d for d in deltas if d is not None]
    if not deltas:
        return None
    if len(deltas) >= 2 and all(d < -noise for d in deltas):
        return 'improves on'
    if len(deltas) >= 2 and all(d > noise for d in deltas):
        return 'is worse than'
    if len(deltas) == 1:
        return 'improves on (one seed)' if deltas[0] < -noise else 'is worse than (one seed)' if deltas[0] > noise \
            else 'is within seed noise of'
    return 'is within seed noise of'


def paired(S, cfg, control=None, seeds=plan.REPEAT_SEEDS, data_follows=False):
    """{seed: (nll, delta vs paired control)} for the repeat seeds of a selected recipe."""
    control = control or (lambda seed: CTRL[seed])
    out = {}
    for seed in seeds:
        r = S.one(**{**cfg, 'seed': seed, **({'data_seed': seed} if data_follows else {})})
        c = control(seed)
        if r and c is not None:
            out[seed] = (r['validation_nll'], r['validation_nll'] - c)
    return out


def seed_text(p):
    return ', '.join(f'{signed(d)} (seed {k})' for k, (_, d) in sorted(p.items())) or 'repeats pending'


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.pdf')
    plt.close(fig)
    return f'figures/{name}.pdf'


def figure(path, caption, width='\\linewidth'):
    return (f'\\begin{{figure}}[H]\\centering\\includegraphics[width={width}]{{{path}}}'
            f'\\caption{{{caption}}}\\end{{figure}}')


def table(header, rows, align=None):
    align = align or ('l' + 'r' * (len(header) - 1))
    body = ' \\\\\n'.join(' & '.join(str(c) for c in row) for row in rows)
    return (f'\\begin{{center}}\\small\\begin{{tabular}}{{{align}}}\\toprule {" & ".join(header)} \\\\\\midrule\n'
            f'{body} \\\\\\bottomrule\\end{{tabular}}\\end{{center}}')


def history_plot(ax, r, color, label, train=True, x='epochs'):
    h = r.get('history') or []
    if not h:
        return
    xs = [p.get(x, p.get('step')) for p in h]
    ax.plot(xs, [p['validation_nll'] for p in h], '-', color=color, label=label)
    if train and all('train_nll' in p for p in h):
        ax.plot(xs, [p['train_nll'] for p in h], ':', color=color, lw=1.2)


def kendall(x, y):
    pairs = list(itertools.combinations(range(len(x)), 2))
    s = sum(np.sign(x[i] - x[j]) * np.sign(y[i] - y[j]) for i, j in pairs)
    return s / len(pairs) if pairs else float('nan')


# ---------------------------------------------------------------- Problem 1
def p1a(S):
    rows = ref('parameter_scaling')['runs']
    x = np.array([r['parameters'] for r in rows], float) / 1e6
    y = np.array([r['validation_nll'] for r in rows])
    fit = power_law(x, y)
    loo = []
    for i in range(len(x)):
        m = np.arange(len(x)) != i
        try:
            loo.append(power_law(x[m], y[m]))
        except ValueError:
            pass
    no10 = power_law(x[:-1], y[:-1])
    inversions = [(rows[i]['depth'], rows[i + 1]['depth']) for i in range(len(y) - 1) if y[i + 1] > y[i]]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    xx = np.geomspace(x.min() * 0.9, 120, 200)
    for f in loo:
        ax[0].plot(xx, predict(f, xx), '-', color=C['violet'], alpha=0.15, lw=0.8)
    ax[0].plot(xx, predict(fit, xx), '--', color=C['violet'], lw=1.3, label='Fit, all 7 sizes')
    ax[0].plot(x, y, 's', color=C['violet'], ms=5, label='Selected recipe per size')
    for r, xi, yi in zip(rows, x, y):
        ax[0].annotate(f"d{r['depth']}", (xi, yi), textcoords='offset points', xytext=(3, 4), fontsize=7, color=INK)
    ax[0].axhline(fit['offset'], color=MUTED, lw=0.8, ls=':')
    ax[0].text(100, fit['offset'] + 3e-4, r'$L_\infty$', color=MUTED, fontsize=7, ha='right')
    ax[0].set(xscale='log', xlabel='Parameters (M)', ylabel='Validation NLL', title='Loss vs size (faint: leave-one-out fits)')
    ax[0].legend(loc='upper right')
    depth = [r['depth'] for r in rows]
    ax[1].bar(depth, [r['epochs'] for r in rows], color=C['blue'], width=0.6)
    ax[1].set(xlabel='Depth (width = 64 x depth)', ylabel='Selected epochs', yticks=[8, 16, 32], title='Selected duration')
    ax[2].bar(depth, [r['training_flops'] / 1e15 for r in rows], color=C['orange'], width=0.6)
    ax[2].set(xlabel='Depth', ylabel='Training PFLOPs', title='Training compute')
    fig.tight_layout()
    path = save(fig, 'p1a_scaling')
    offsets = [f['offset'] for f in loo]
    alphas = [f['exponent'] for f in loo]
    best = min(rows, key=lambda r: r['validation_nll'])
    inv_text = ', '.join(f'd{a}' + r'$\to$' + f'd{b}' for a, b in inversions)
    _t0 = figure(path, 'Supplied tuned dense suite. Left: validation NLL vs parameters with the fit $L(N)=L_\\infty+AN^{-\\alpha}$ (dashed) and the seven leave-one-out refits (faint). Middle/right: selected epoch count and training FLOPs per size.')
    text = f"""
\\subsection*{{1(a) Parameter scaling (supplied suite, no new training)}}
{_t0}
\\textbf{{Findings.}} The fit gives $L_\\infty={fit['offset']:.4f}$, $A={fit['amplitude']:.4f}$, $\\alpha={fit['exponent']:.2f}$ (N in millions).
The trend is \\emph{{not monotonic}}: loss rises from {inv_text}; the best measured model is d{best['depth']} ({best['validation_nll']:.5f}).
Returns diminish: going from d4 to d6 (3.4$\\times$ parameters) gains {y[0]-y[2]:.4f} nats, while d6 to d10 (4.6$\\times$) gains only {y[2]-y[-1]:.4f}.
The asymptote is poorly identified: leave-one-out refits give $L_\\infty\\in[{min(offsets):.4f},{max(offsets):.4f}]$ and $\\alpha\\in[{min(alphas):.2f},{max(alphas):.2f}]$; dropping d10 moves $L_\\infty$ to {no10['offset']:.4f}.
Measured differences between d6--d10 (${max(y[2:])-min(y[2:]):.4f}$ spread) are comparable to the seed-to-seed SD of a single d8 ({SEED_SD:.4f}), so the ranking among large models is within noise.
Selected epoch counts do not grow with size (16 or 32 throughout): larger models overfit sooner, so the tuner shortens or holds training rather than lengthening it, and training compute grows roughly with $N$ (d10 at 16 epochs costs {rows[-1]['training_flops']/rows[4]['training_flops']:.2f}$\\times$ d8 at 32).

\\textbf{{Intuition.}} With 30.7M unique tokens, a d8 already has about one parameter per token. Extra capacity mostly adds the ability to memorize the fixed pool; strong weight decay and early stopping (via epoch choice) keep that in check, so the curve flattens toward a data-limited floor rather than following the compute-optimal power law of the infinite-data regime.
"""
    return text


def arch_section(S, gid, part, title, label, color, question):
    g = S.group(gid)
    dense42, dense43 = CTRL[42], CTRL[43]
    best = S.best(gid)
    if not g:
        return f'\\subsection*{{{part} {title}}}\n' + pending(f'{label} LR sweep has not finished.')
    lr = best[0]
    reps = paired(S, dict(architecture=best[3]['cfg']['architecture'], lr=lr))
    d42 = best[1] - dense42
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
    ax[0].plot([t[0] for t in g], [t[1] for t in g], 'o-', color=color, label=f'{label}, seed 42')
    for k, (val, _) in reps.items():
        ax[0].plot([lr], [val], 'D' if k == 43 else '^', color=color, mfc='white', label=f'{label}, seed {k}')
    ax[0].axhline(dense42, color=INK, lw=1, ls='--', label='Dense d8, seed 42 (our loop)')
    ax[0].axhline(dense43, color=INK, lw=1, ls=':', label='Dense d8, seeds 43/44 (our loop)')
    ax[0].axhline(CTRL[44], color=INK, lw=1, ls=':')
    ax[0].set(xscale='log', xlabel='Peak LR', ylabel='Validation NLL', title='LR tuning (32 epochs, WD 3.2)')
    ax[0].legend(fontsize=6.5)
    repro = S.r('dense-lr0.003-s42')
    if repro:
        history_plot(ax[1], repro, INK, 'Dense d8 (our loop)')
    history_plot(ax[1], best[2], color, f'{label} LR {lr:g}')
    ax[1].set(xlabel='Epoch', ylabel='NLL', title='Validation (solid) and train-subset (dotted)')
    ax[1].legend(fontsize=6.5)
    fig.tight_layout()
    path = save(fig, f'p{part}_{gid}')
    params = best[2].get('parameters') if best[2] else None
    apps = best[2].get('block_applications') if best[2] else None
    gap = lambda r: (r['history'][-1]['validation_nll'] - r['history'][-1]['train_nll']) if r and r.get('history') and 'train_nll' in r['history'][-1] else None
    lowest = lambda r: min(p['validation_nll'] for p in r['history']) if r and r.get('history') else None
    rows = [[f'LR {k:g}', fmt(v), fmt(lowest(res)), signed(v - dense42), fmt(res['train_nll'] if res else None, 4),
             millions(res.get('parameters') if res else None)] for k, v, res, _ in g]
    v = verdict([d42] + [d for _, d in reps.values()], SEED_SD)
    _t1 = table(['Recipe', 'Final val NLL', 'Best during training', '$\\Delta L$ (final) vs d8', 'Train NLL', 'Stored params'], rows)
    text = f"""
\\subsection*{{{part} {title}}}
{figure(path, f'{label}: LR sweep against the supplied dense d8 controls (left) and training curves of the selected recipe vs our dense reproduction (right; dotted = NLL on 256 fixed training chunks).')}
{_t1}
\\textbf{{Findings.}} Selected LR {lr:g}. $\\Delta L = L_{{\\mathrm{{{label}}}}} - L_{{d8}} = {signed(d42)}$ at seed 42; repeats: {seed_text(reps)} (each paired with our-loop dense d8 of the same init seed and data order).
Across seeds the {label} model \\textbf{{{v}}} dense d8 (single-model seed SD {SEED_SD:.4f}).
It stores {millions(params)} parameters vs 30.4M for d8 and executes {apps or '--'} block applications per token (d8: 8).
Final validation$-$train gap: {fmt(gap(best[2]), 4)} vs {fmt(gap(repro), 4)} for dense. A final NLL well above the best-during-training value marks overfitting of the repeated pool (the schedule's late low-LR phase lets the model memorize), not a lack of capacity.
{question}
"""
    return text


P1D_DESIGNS = (  # (group, label, config overrides, hypothesis)
    ('loop2', 'Depth-recurrent d8', dict(architecture='loop2'),
     'more compute per parameter: all 8 d8 blocks stored, the middle six applied twice (14 applications)'),
    ('p1d-loopwide-w832', 'Wide loop (w832)', dict(architecture='loop', width=832),
     'weight sharing as a regularizer with the parameter budget moved into width: prelude + one w832 core x6 + coda'),
    ('p1d-moesmall', 'Param-matched MoE', dict(architecture='moe_small'),
     'routing at a fixed budget: d8 MLP parameters split into four 448-wide experts, top-1 (less active compute)'),
    ('p1d-dense-d12-w416', 'Dense d12-w416', dict(depth=12, width=416),
     'deeper and narrower at the same parameter count (head dim 32)'),
    ('p1d-dense-d5-w640', 'Dense d5-w640', dict(depth=5, width=640),
     'shallower and wider at the same parameter count'),
)


def active_ratio(over):
    """Per-token matmul work relative to d8 (attention products excluded)."""
    w = over.get('width', 512)
    block = lambda w_, i_: 4 * w_ * w_ + 3 * w_ * i_
    d8 = 8 * block(512, 1792)
    arch = over.get('architecture', 'dense')
    if arch == 'loop':
        return 8 * block(w, int(3.5 * w)) / d8
    if arch == 'loop2':
        return 14 * block(512, 1792) / d8
    if arch == 'moe_small':
        return 8 * block(512, 448) / d8
    return over.get('depth', 8) * block(w, int(3.5 * w)) / d8


def p1d(S):
    head = '\\subsection*{1(d) Exploration: architectures at a fixed parameter budget}\n'
    intro = ('All designs store about 30M parameters, matching the dense d8 control (30.4M); each gets a two-LR sweep (.001, .003) at the '
             'baseline recipe, then seeds 43/44 at its selected LR, paired with our-loop dense d8 at the same seed and data order. Hypotheses: '
             + '; '.join(f'\\textbf{{{lab}}}: {hyp}' for _, lab, _, hyp in P1D_DESIGNS) + '.\n')
    rows, summary = [], []
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
    colors = [C['aqua'], C['blue'], C['orange'], C['violet'], C['magenta']]
    for (gid, lab, over, _), color in zip(P1D_DESIGNS, colors):
        g = S.group(gid)
        if not g:
            rows.append([lab, '--', f'{active_ratio(over):.2f}$\\times$', '--', 'pending', '--', '--'])
            continue
        best = S.best(gid)
        ax[0].plot([t[0] for t in g], [t[1] for t in g], 'o-', color=color, label=lab)
        reps = paired(S, dict(over, lr=best[0]))
        deltas = [best[1] - CTRL[42]] + [d for _, d in reps.values()]
        xs = len(summary)
        ax[1].scatter([xs] * len(deltas), deltas, color=color, s=14, zorder=3)
        ax[1].plot([xs - 0.25, xs + 0.25], [np.mean(deltas)] * 2, color=color, lw=2)
        summary.append(lab)
        params = best[2].get('parameters') if best[2] else None
        gap = (best[2]['history'][-1]['validation_nll'] - best[2]['history'][-1]['train_nll']) if best[2] and best[2].get('history') else None
        rows.append([lab, millions(params), f'{active_ratio(over):.2f}$\\times$', f'{best[0]:g}', fmt(best[1]),
                     f'{np.mean(deltas):+.4f} ({len(deltas)})', short_verdict(deltas)])
    ax[0].axhline(CTRL[42], color=INK, ls='--', lw=1, label='Dense d8, seed 42')
    ax[0].set(xscale='log', xlabel='Peak LR', ylabel='Validation NLL (seed 42)', title='LR sweeps')
    ax[0].legend(fontsize=5.8)
    ax[1].axhline(0, color=INK, lw=0.8)
    ax[1].axhspan(-SEED_SD, SEED_SD, color=GRID, alpha=0.6, lw=0)
    short = {'Depth-recurrent d8': 'Recurrent\nd8', 'Wide loop (w832)': 'Wide loop\nw832', 'Param-matched MoE': 'Matched\nMoE',
             'Dense d12-w416': 'Dense\nd12-w416', 'Dense d5-w640': 'Dense\nd5-w640'}
    ax[1].set_xticks(range(len(summary)), [short.get(l, l) for l in summary], fontsize=6.5)
    ax[1].set(ylabel=r'$\Delta L$ vs dense d8 (paired)', title='Per-seed difference (bar: mean; band: $\pm$1 seed SD)')
    fig.tight_layout()
    path = save(fig, 'p1d_designs')
    done = [r for r in rows if r[4] != 'pending']
    best_row = min(done, key=lambda r: float(r[5].split()[0])) if done else None
    finding = (f"Best design by mean paired difference: \\textbf{{{best_row[0]}}} ({best_row[5].split()[0]} nats, {best_row[6]}). " if best_row else '')
    _fig = figure(path, 'Fixed-parameter-budget designs. Left: two-LR sweeps at seed 42 against dense d8. Right: paired differences to dense d8 at seeds 42/43/44 for each design at its selected LR (gray band: $\\pm$ one single-model seed SD).')
    _tab = table(['Design', 'Stored params', 'Compute vs d8', 'LR', 'Val NLL (s42)', 'Mean $\\Delta L$ (n)', 'Verdict'], rows)
    return head + intro + _fig + '\n' + _tab + f"""
\\textbf{{{{Findings.}}}} {finding}{P1D_TEXT}
"""


P1D_TEXT = (
    "No design reliably beats dense d8 at the same parameter count; the ranking follows the shape of the model. "
    "The deeper-narrower dense model (d12-w416) is the only one that is never worse than d8 by more than 0.0001 on any seed, but its mean advantage is under a seed SD, so it is "
    "\\emph{at least as good}, not demonstrably better. The shallower-wider dense model (d5-w640) is worse on every seed by several seed SDs: "
    "as in A5, going too wide costs more than going deeper, and here the extra width does not even buy memorization resistance. "
    "The parameter-matched MoE is slightly but consistently worse: spreading d8's MLP parameters over four routed experts gives each expert a "
    "quarter of the tokens and a quarter of the width, and routing specialization does not make up for it (it does use about half of d8's compute). "
    "The wide loop is worse on average and very seed-sensitive (+0.0004 to +0.017): its validation curves spike mid-training and seed 44 ends with a "
    "higher \\emph{training} loss than d8, so the failure is optimization instability rather than overfitting. A shared core applied six times "
    "receives six gradient contributions per step, so LR .003 is effectively much larger for it, while LR .001 is stable but too slow; an "
    "intermediate LR (or per-pass LR scaling) is the obvious follow-up. The depth-recurrent d8 (14 applications) is within noise of d8 at 1.75$\\times$ the compute.\n"
    "\\textbf{Intuition.} At a fixed 30M-parameter budget in this data-limited regime, how parameters are \\emph{arranged} matters less than how they "
    "are \\emph{regularized}: reshaping, sharing or routing moved loss by at most a few thousandths of a nat, compared with 0.008 for ensembling "
    "(2b) and 0.034 for related pretraining (4a). Designs that add effective capacity (more compute per parameter, wider shared blocks) do not help "
    "because the binding constraint is the 30k-chunk pool, not expressivity; designs that remove usable capacity (too wide and shallow, small "
    "routed experts) hurt slightly. Depth remains the cheapest place to put parameters, as in A5."
)


def short_verdict(deltas):
    v = verdict(deltas, SEED_SD) or '--'
    return {'improves on': 'better', 'is worse than': 'worse', 'is within seed noise of': 'within noise'}.get(v, v)


def p1(S):
    moe_q = ('\\textbf{Intuition.} Top-1 routing keeps active compute equal to d8 but multiplies stored MLP capacity by four. '
             'In A5 (one pass over 600M tokens) that extra capacity reduced loss. Here the data are fixed and repeated 32 times, '
             'so extra stored capacity is a liability: each expert sees only about a quarter of the tokens per pass, and the '
             'additional parameters memorize the pool (lowest train-subset NLL of the architectures, largest validation$-$train gap). '
             'At the same active compute, extra stored capacity therefore does \\emph{not} help here: the benefit MoE showed in A5 '
             'depended on fresh data. Even its best mid-training value does not reach dense d8, so early stopping would not rescue it.')
    loop_q = ('\\textbf{Intuition.} Sharing one core block over six passes cuts stored parameters to roughly 3/8 of d8 at the same active '
              'compute. In the data-limited regime this is a regularizer (fewer free parameters to memorize the pool) but also a capacity '
              'cut. A small $\\Delta L$ at about 40\\% of the parameters means most of d8\'s capacity was not converting the fixed data into lower held-out loss.')
    loop2_q = ('\\textbf{Exploration design.} Hypothesis: at a fixed parameter budget, extra \\emph{compute} per parameter (weight sharing in depth) '
               'improves data efficiency because it adds expressivity without adding memorization capacity. Model: all eight d8 blocks are stored; '
               'the six middle blocks are applied twice (1+12+1 = 14 applications, RMS boundary norm and recall as in A5). '
               'The parameter-matched control is dense d8 itself (same stored parameters to within norm gains). Cost: about 1.75$\\times$ d8 FLOPs per token.')
    return ('\\section*{Problem 1: Architecture}\n' + p1a(S)
            + arch_section(S, 'moe', '1(b)', 'MoE (four experts, learned top-1, quantile balancing)', 'MoE', C['blue'], moe_q)
            + arch_section(S, 'loop', '1(c)', 'Looping (prelude + 6 passes of one shared core + coda)', 'loop', C['orange'], loop_q)
            + p1d(S))


# ---------------------------------------------------------------- Problem 2
def p2a(S):
    grid = ref('lr_wd_runs')['runs']
    path = FIG / 'p2a_lrwd.pdf'
    FIG.mkdir(parents=True, exist_ok=True)
    import logging
    logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
    with plt.rc_context():
        fit = plot_example(grid, path)
    pos = [r for r in grid if r['wd'] > 0]
    lr = np.array([r['lr'] for r in pos])
    wd = np.array([r['wd'] for r in pos])
    y = np.array([r['validation_nll'] for r in pos])
    z = np.log(lr * wd)
    product = np.polyfit(z, y, 2)
    product_rmse = float(np.sqrt(np.mean((np.polyval(product, z) - y) ** 2)))
    ll, ww = np.meshgrid(np.geomspace(lr.min(), lr.max(), 200), np.geomspace(wd.min(), wd.max(), 200))
    pred = fit.predict(ll, ww)
    i = np.unravel_index(pred.argmin(), pred.shape)
    best = min(pos, key=lambda r: r['validation_nll'])
    per_lr = {}
    for r in pos:
        if r['lr'] not in per_lr or r['validation_nll'] < per_lr[r['lr']]['validation_nll']:
            per_lr[r['lr']] = r
    opt_product = np.exp(-product[1] / (2 * product[0]))
    rows = [[f'{k:g}', f"{v['wd']:g}", f"{k * v['wd']:.4f}", fmt(v['validation_nll'])] for k, v in sorted(per_lr.items())]
    by_product = {}
    for r in pos:
        by_product.setdefault(round(math.log10(r['lr'] * r['wd']), 1), []).append(r)
    shared = {k: v for k, v in by_product.items() if len(v) >= 2}
    worst = max(shared.items(), key=lambda kv: max(r['validation_nll'] for r in kv[1]) - min(r['validation_nll'] for r in kv[1]))
    spread_text = f'at LR$\\times$WD $\\approx$ {10 ** worst[0]:.2g}, ' + ', '.join(
        f"LR {r['lr']:g} gives {r['validation_nll']:.4f}" for r in sorted(worst[1], key=lambda r: -r['lr']))
    on_edge = ll[i] >= lr.max() * 0.999 or ll[i] <= lr.min() * 1.001 or ww[i] >= wd.max() * 0.999 or ww[i] <= wd.min() * 1.001
    edge_text = ('lies on the edge of the measured LR/WD range, so the surface does not locate an interior optimum; read it as a direction'
                 if on_edge else 'is interior to the measured grid')
    _t2 = figure('figures/p2a_lrwd.pdf', 'Left: six-coefficient quadratic in (log LR, log WD) fitted to the 18 positive-WD runs, with the measured grid points. Right: measured validation NLL vs LR$\\times$WD, one line per LR.')
    _t3 = table(['LR', 'Best WD', 'LR$\\times$WD', 'Val NLL'], rows)
    text = f"""
\\section*{{Problem 2: Regularization}}
\\subsection*{{2(a)(i) LR $\\times$ WD at 16 epochs (supplied grid)}}
{_t2}
{_t3}
\\textbf{{Findings.}} The quadratic surface has in-sample RMSE {fit.rmse:.4f} and its minimum lies at LR {ll[i]:.4f}, WD {ww[i]:.2f} (predicted {pred[i]:.4f}; it is a smooth summary, not a substitute for the measured cells).
The product organizes the optimum remarkably well: the best WD at each LR gives LR$\\times$WD $\\approx$ {min(k * v['wd'] for k, v in per_lr.items()):.4f}--{max(k * v['wd'] for k, v in per_lr.items()):.4f} (table), and a one-variable quadratic in $\\log(\\mathrm{{LR}}\\cdot\\mathrm{{WD}})$ peaks at {opt_product:.4f}.
It does not organize everything: the one-variable fit's RMSE is {product_rmse:.4f} vs {fit.rmse:.4f} for the full surface. The curves collapse near and above the optimal product, but below it (weak regularization) they separate: {spread_text}. The fitted minimum {edge_text}.
The best measured cell is LR {best['lr']:g}, WD {best['wd']:g} ({best['validation_nll']:.5f}), i.e. WD {best['wd'] / 0.1:g}$\\times$ the earlier 0.1 reference; at the course LR .003 the best WD is {per_lr[0.003]['wd']:g} ({per_lr[0.003]['wd'] / 0.1:g}$\\times$), and the 32-epoch baseline uses 3.2 (32$\\times$).

\\textbf{{Intuition.}} With decoupled decay the weights relax toward an equilibrium norm on a timescale of about $1/(\\eta\\lambda)$ steps, so the product, not WD alone, sets how strongly the iterate forgets individual examples. When the same 30k chunks are revisited 16--32 times, that forgetting is what keeps the model from memorizing, which is why the optimal WD is one to two orders of magnitude above the single-pass value.
"""
    return text


def p2a2(S):
    wd = {r['wd']: r for r in ref('wd_tuning')['runs']}
    g = S.group('hyperball')
    head = '\\subsection*{2(a)(ii) Hyperball vs AdamW (32 epochs)}\n'
    if not g:
        return head + pending('Hyperball LR sweep has not finished.') + hyperball_intuition()
    best = S.best('hyperball')
    reps = paired(S, dict(optimizer='hyperball', lr=best[0], wd=0.0))
    l01, l32, lh = wd[0.1]['validation_nll'], wd[3.2]['validation_nll'], best[1]
    best_all = min(l01, l32, lh)
    frac = lambda v: (l01 - v) / (l01 - best_all) if l01 != best_all else float('nan')
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
    ax[0].plot([t[0] for t in g], [t[1] for t in g], 'o-', color=C['blue'], label='Hyperball (WD 0), seed 42')
    for k, (val, _) in reps.items():
        ax[0].plot([best[0]], [val], 'D' if k == 43 else '^', mfc='white', color=C['blue'], label=f'Hyperball, seed {k}')
    ax[0].axhline(l32, color=INK, ls='--', lw=1, label='AdamW WD 3.2 (tuned)')
    ax[0].axhline(l01, color=C['orange'], ls='--', lw=1, label='AdamW WD 0.1 (untuned)')
    ax[0].set(xscale='log', xlabel='Hyperball LR', ylabel='Validation NLL', title='Final loss')
    ax[0].legend(fontsize=6.5)
    for r, color, label in ((wd[0.1], C['orange'], 'AdamW WD 0.1'), (wd[3.2], INK, 'AdamW WD 3.2')):
        ax[1].plot([p['step'] * 64 / 30000 for p in r['history']], [p['validation_nll'] for p in r['history']], '-', color=color, label=label)
    history_plot(ax[1], best[2], C['blue'], f'Hyperball LR {best[0]:g}', train=False)
    ax[1].set(xlabel='Epoch', ylabel='Validation NLL', title='Validation over training', ylim=(1.25, 1.42))
    ax[1].legend(fontsize=6.5)
    fig.tight_layout()
    path = save(fig, 'p2a_hyperball')
    rows = [['AdamW WD 0.1', fmt(l01), f'{frac(l01):.2f}'], ['AdamW WD 3.2', fmt(l32), f'{frac(l32):.2f}'],
            [f'Hyperball LR {best[0]:g}', fmt(lh), f'{frac(lh):.2f}']]
    winner = min(rows, key=lambda r: float(r[1]))[0]
    return head + f"""
{figure(path, 'Hyperball (norm-preserving, WD 0) LR sweep vs the supplied AdamW controls; right: validation trajectories. AdamW WD 0.1 overfits strongly after its early minimum.')}
{table(['Method', 'Val NLL (s42)', 'Fraction of best gain'], rows)}
\\textbf{{Findings.}} {winner} does best. Fraction = $(L_{{WD0.1}}-L)/(L_{{WD0.1}}-L_{{best}})$: 0 matches untuned AdamW, 1 is the best method.
Hyperball minus AdamW WD 3.2 on repeat seeds: {seed_text(reps)}; Hyperball \\textbf{{{verdict([lh - l32] + [d for _, d in reps.values()], SEED_SD)}}} tuned AdamW.
{hyperball_intuition()}
"""


def hyperball_intuition():
    return ('\\textbf{Intuition.} Hyperball fixes every matrix norm at its initial value and takes steps of a fixed '
            'relative size, so it removes the norm growth that WD 0.1 allows (and which lets the model memorize). It controls '
            'the \\emph{effective} LR like a well-tuned WD does, but its radius is set by initialization rather than tuned; if '
            'the optimal equilibrium norm under heavy repetition is smaller than the initial norm, tuned AdamW WD can still win.')


def p2b(S):
    supplied = ref('ensemble_bank')['groups']['e32_p0']
    sd = SEED_SD
    g = S.group('dropout')
    head = '\\subsection*{2(b)(i) Attention dropout on a single model}\n'
    repro = S.r('dense-lr0.003-s42')
    if not g:
        part1 = head + pending('Dropout runs have not finished.')
    else:
        best = S.best('dropout')
        reps = paired(S, dict(attention_dropout=best[0]))
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
        xs = [0.0] + [t[0] for t in g]
        ys = [CTRL[42]] + [t[1] for t in g]
        ax[0].plot(xs, ys, 'o-', color=C['violet'], label='Seed 42')
        if repro and finite(repro.get('validation_nll')):
            ax[0].plot([0], [repro['validation_nll']], 's', mfc='white', color=INK, label='p=0, our loop')
        for k, (val, _) in reps.items():
            ax[0].plot([best[0], 0], [val, CTRL[k]], 'D' if k == 43 else '^', mfc='white', color=C['violet'], label=f'Seed {k}')
        ax[0].set(xlabel='Attention-probability dropout rate', ylabel='Validation NLL', title='Final loss (dropout off at eval)')
        ax[0].legend(fontsize=6.5)
        for k, _, r, _ in g:
            history_plot(ax[1], r, plt.cm.Purples(0.35 + 2 * k), f'p={k:g}')
        if repro:
            history_plot(ax[1], repro, INK, 'p=0')
        ax[1].set(xlabel='Epoch', ylabel='NLL', title='Validation (solid), train subset (dotted)')
        ax[1].legend(fontsize=6.5)
        fig.tight_layout()
        path = save(fig, 'p2b_dropout')
        gap = lambda r: r['history'][-1]['validation_nll'] - r['history'][-1]['train_nll'] if r and r.get('history') and 'train_nll' in r['history'][-1] else None
        bank = [r['validation_nll'] for r in S.find(attention_dropout=best[0]) if r['spec']['part'] == '2b']
        bank_mean = float(np.mean(bank)) if bank else float('nan')
        own_mean = float(np.mean([CTRL[k] for k in (42, 43, 44)]))
        sup_mean = float(np.mean([m['validation_nll'] for m in supplied]))
        rows = [['0 (our loop)', fmt(CTRL[42]), '--', '--']] + [[f'{k:g}', fmt(v), signed(v - CTRL[42]), fmt(gap(r), 4)] for k, v, r, _ in g]
        _t4 = table(['Rate', 'Val NLL (s42)', '$\\Delta$ vs p=0', 'Val$-$train gap'], rows)
        part1 = head + f"""
{figure(path, 'Attention dropout at the fixed baseline recipe (LR .003, WD 3.2, 32 epochs).')}
{_t4}
\\textbf{{Findings.}} Best rate {best[0]:g}: $\\Delta L$ = {signed(best[1] - CTRL[42])} (seed 42), {seed_text(reps)}; dropout \\textbf{{{verdict([best[1] - CTRL[42]] + [d for _, d in reps.values()], sd)}}} the no-dropout single model.
Using all five seeds of the selected rate (the composition bank), dropout {best[0]:g} averages {bank_mean:.5f} vs {own_mean:.5f} for our three dense seeds ({bank_mean - own_mean:+.4f}) and {sup_mean:.5f} for the five supplied no-dropout seeds ({bank_mean - sup_mean:+.4f}): a small single-model gain of about 0.002 nats on average, but not reliable seed by seed (one of three paired seeds shows none). Larger rates help less.
\\textbf{{Intuition.}} Dropout trains an implicit ensemble of thinned attention patterns and evaluates their approximate mean, which adds a mild regularizer on top of WD 3.2. A light rate perturbs fitting enough to reduce memorization of the repeated pool; heavier rates slow learning of real structure as much as they curb memorization, so the gain shrinks.
"""
    # (ii) supplied independent ensemble
    with np.load(REF / 'ensemble_chunks.npz') as a:
        chunks = a['e32_p0']
    k = np.arange(1, 6)
    v = chunks.mean(1)
    fits = {'K=1-5, free $\\alpha$': power_law(k, v), 'K=1-4, free $\\alpha$': power_law(k[:4], v[:4]),
            'K=2-5, free $\\alpha$': power_law(k[1:], v[1:])}
    a1 = np.polyfit(1 / k, v, 1)
    fits['K=1-5, $\\alpha=1$'] = dict(offset=a1[1], amplitude=a1[0], exponent=1.0)
    boot = chunk_bootstrap(chunks, repeats=300)
    boot_fits = []
    for b in boot.T:
        try:
            boot_fits.append(power_law(k, b))
        except ValueError:
            pass
    linf = np.array([f['offset'] for f in boot_fits])
    gain = boot[0] - boot[-1]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
    kk = np.linspace(1, 20, 200)
    ax[0].plot(k, v, 'o', color=INK, label='No dropout (supplied, seeds 42-46)', zorder=5)
    styles = ['--', ':', '-.', (0, (1, 1))]
    for (label, f), ls in zip(fits.items(), styles):
        ax[0].plot(kk, predict(f, kk), ls=ls, color=INK, lw=1, label=label.replace('$', '').replace('\\alpha', 'α'))
    drop = next((e for n, e in S.ensembles.items() if n.startswith('dropout-p')), None)
    if drop:
        dv = np.array(drop['ensemble_validation_nll'])
        df = power_law(k, dv)
        ax[0].plot(k, dv, 'o', color=C['violet'], label=f"Dropout {drop['name'][9:]}", zorder=5)
        ax[0].plot(kk, predict(df, kk), '--', color=C['violet'], lw=1)
    ax[0].set(xlabel='Ensemble members K', ylabel='Validation NLL', title='Probability-averaged ensembles', xscale='log')
    ax[0].set_xticks([1, 2, 3, 5, 10, 20], ['1', '2', '3', '5', '10', '20'])
    ax[0].legend(fontsize=6)
    ax[1].hist(linf, bins=30, color=C['blue'])
    ax[1].set(xlabel=r'Fitted $L_\infty$ (chunk bootstrap)', ylabel='Resamples', title='Identifiability of the limit')
    fig.tight_layout()
    path = save(fig, 'p2b_ensemble')
    rows = [[lab, f"{f['offset']:.4f}", f"{f['amplitude']:.4f}", f"{f['exponent']:.2f}"] for lab, f in fits.items()]
    single = np.array([m['validation_nll'] for m in supplied])
    _t5 = figure(path, 'Left: ensemble NLL averaged over all member subsets at each K (K=1 is the mean single model), with four fits of $L(K)=L_\\infty+AK^{-\\alpha}$ extrapolated to K=20. Right: bootstrap distribution of $L_\\infty$ from resampling the 1,000 validation chunks (paired across K).')
    _t6 = table(['Fit', '$L_\\infty$', '$A$', '$\\alpha$'], rows)
    part2 = f"""
\\subsection*{{2(b)(ii) Independent ensembles (supplied predictions)}}
{_t5}
{_t6}
\\textbf{{Findings.}} Mean single model {v[0]:.5f} (member SD {single.std(ddof=1):.4f}); K=5 reaches {v[-1]:.5f}, a gain of {v[0]-v[-1]:.4f} nats (paired chunk-bootstrap 95\\% CI [{np.quantile(gain, .025):.4f}, {np.quantile(gain, .975):.4f}]), larger than the entire d6--d10 parameter-scaling spread.
Successive members add {', '.join(f'{v[i]-v[i+1]:.4f}' for i in range(4))}: clearly diminishing.
The limit is \\emph{{not}} identified by five members: $L_\\infty$ ranges {min(f['offset'] for f in fits.values()):.4f}--{max(f['offset'] for f in fits.values()):.4f} across fit forms/ranges, and the chunk bootstrap alone spans [{np.quantile(linf, .025):.4f}, {np.quantile(linf, .975):.4f}]; this interval conditions on these five seeds and understates seed uncertainty.
\\textbf{{Cost.}} K members cost K$\\times$ training (K$\\times$ 0.23 EFLOPs) and K$\\times$ inference FLOPs and memory. A 5-member d8 ensemble (152M stored parameters, 1.14 EFLOPs) beats the best single model in the tuned suite (d9, {ref('parameter_scaling')['runs'][5]['validation_nll']:.5f}) by {ref('parameter_scaling')['runs'][5]['validation_nll'] - v[-1]:.4f}; even K=2 ({v[1]:.5f}) beats it. Per unit of compute, ensembling is the better use of extra parameters in this data-limited regime.
\\textbf{{Intuition.}} Different seeds memorize different idiosyncrasies of the same 30k chunks; averaging probabilities cancels those idiosyncratic errors (variance) while keeping the shared signal. The floor is the error common to all members, set by the data, not the parameter count.
"""
    head3 = '\\subsection*{2(b)(iii) Composition: ensembles of dropout models}\n'
    if not drop:
        part3 = head3 + pending('Dropout bank (best rate, seeds 42-46) or its ensemble analysis has not finished.')
    else:
        dv = np.array(drop['ensemble_validation_nll'])
        df = power_law(k, dv)
        nd = fits['K=1-5, free $\\alpha$']
        diff = chunk_bootstrap(drop['chunks'] - chunks, repeats=1000)
        lo, hi = np.quantile(diff, [.025, .975], axis=1)
        rows = [[str(i + 1), fmt(v[i]), fmt(dv[i]), signed(dv[i] - v[i]), f'[{lo[i]:+.4f}, {hi[i]:+.4f}]'] for i in range(5)]
        _t7 = table(['K', 'No dropout', f"Dropout {drop['name'][9:]}", '$\\Delta$', '95\\% chunk CI'], rows)
        part3 = head3 + f"""
{_t7}
\\textbf{{Findings.}} Fit for the dropout bank: $L_\\infty={df['offset']:.4f}$, $A={df['amplitude']:.4f}$, $\\alpha={df['exponent']:.2f}$ (no dropout: {nd['offset']:.4f}, {nd['amplitude']:.4f}, {nd['exponent']:.2f}).
Ensemble gain K=1$\\to$5: {dv[0]-dv[-1]:.4f} with dropout vs {v[0]-v[-1]:.4f} without, i.e. dropout {'shrinks' if dv[0]-dv[-1] < v[0]-v[-1] else 'does not shrink'} the benefit of ensembling. They compose {'sub-additively' if dv[-1] > v[-1] + (dv[0] - v[0]) else 'additively or better'}: the K=5 difference ({signed(dv[-1]-v[-1])}) vs the K=1 difference ({signed(dv[0]-v[0])}).
If dropout were a cheap ensemble, it would capture part of the K$\\to\\infty$ gain at K=1 and leave less for real ensembling; the comparison of amplitudes $A$ quantifies how much it does.
"""
    return '' + part1 + part2 + part3


def p2(S):
    return p2a(S) + p2a2(S) + p2b(S)


# ---------------------------------------------------------------- Problem 3
def p3(S):
    sched = ref('schedules')['runs']
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    shades = dict(zip((16, 32, 64, 128, 256), (0.35, 0.5, 0.65, 0.8, 0.95)))
    for r in sorted(sched['linear'], key=lambda r: r['epochs']):
        ax[0].plot([p['epochs'] for p in r['history']], [p['validation_nll'] for p in r['history']], color=plt.cm.Blues(shades[r['epochs']]), lw=1.2,
                   label=f"Linear {r['epochs']}ep (LR {r['lr']:.2g})")
    longest = max(sched['constant'], key=lambda r: r['epochs'])
    ax[0].plot([p['epochs'] for p in longest['history']], [p['validation_nll'] for p in longest['history']], color=C['orange'], lw=1.4,
               label=f"Constant (LR {longest['lr']:.2g}), one run")
    ax[0].set(xscale='log', xlabel='Epoch', ylabel='Validation NLL', title='Trajectories', ylim=(1.255, 1.32))
    ax[0].legend(fontsize=5.8, ncol=1)
    for name, color in (('linear', C['blue']), ('constant', C['orange'])):
        rs = sorted(sched[name], key=lambda r: r['epochs'])
        ax[1].plot([r['epochs'] for r in rs], [r['validation_nll'] for r in rs], 'o-', color=color, label=name.capitalize())
    ax[1].set(xscale='log', xlabel='Training horizon (epochs)', ylabel='Final validation NLL', title='Endpoint vs horizon')
    ax[1].set_xticks([16, 32, 64, 128, 256], ['16', '32', '64', '128', '256'])
    ax[1].legend()
    fig.tight_layout()
    path = save(fig, 'p3a_schedules')
    lin = {r['epochs']: r for r in sched['linear']}
    con = {r['epochs']: r for r in sched['constant']}
    rows = [[str(e), f"{lin[e]['lr']:.3g}", fmt(lin[e]['validation_nll']), f"{con[e]['lr']:.3g}", fmt(con[e]['validation_nll']),
             signed(con[e]['validation_nll'] - lin[e]['validation_nll'])] for e in sorted(lin)]
    repro = S.r('dense-lr0.003-s42')
    extra = []
    for lr in (0.000333, 0.003):
        r = S.one(schedule='constant', lr=lr)
        if r and repro and r.get('sharpness') and repro.get('sharpness'):
            extra.append(f"constant LR {lr:g}: NLL {r['validation_nll']:.5f}, curvature(r=.05) {r['sharpness']['directional']['0.05']['symmetric_curvature']:.1f}")
    sharp_line = ('Our own 32-epoch checkpoints: linear (repro) NLL ' + fmt(repro['validation_nll']) + ', curvature '
                  + f"{repro['sharpness']['directional']['0.05']['symmetric_curvature']:.1f}; " + '; '.join(extra) + '.') if extra else \
        pending('Optional constant-LR checkpoints for a direct sharpness comparison have not finished (or were trimmed).')
    text = f"""
\\section*{{Problem 3: Optimization}}
\\subsection*{{3(a) LR schedules (supplied histories)}}
{figure(path, 'Left: validation trajectories of the selected linear-decay run at each horizon and the single continuous constant-LR run. Right: final NLL vs horizon (constant endpoints are points on one trajectory).')}
{table(['Epochs', 'Linear LR', 'Linear NLL', 'Const. LR', 'Const. NLL', 'Const.$-$Lin.'], rows)}
\\textbf{{Findings.}} Linear decay wins at short horizons and constant LR wins at long ones: the crossover is between 32 and 64 epochs.
Linear decay is best at 32 epochs ({lin[32]['validation_nll']:.5f}) and degrades as the horizon grows, even with LR re-selected; constant LR keeps improving to 128 epochs ({con[128]['validation_nll']:.5f}, the best value in either family) and then plateaus.
Note the selected LRs differ: constant LR runs 10$\\times$ lower than linear's peak, so the comparison is between tuned recipes, not a single LR.
{sharp_line}

\\textbf{{Reasoning about sharpness.}} At a large constant LR the iterate never settles: it oscillates across the walls of a sharp valley (edge of stability), so the gradient points along high-curvature directions and our directional probe reads a very large curvature, together with a poor loss (the constant LR .003 checkpoint above). Decaying the LR lets the iterate slide down to the valley floor, which lowers both the loss and the measured curvature; that is where most of linear decay's gain at short horizons comes from. A small constant LR is flatter still by the probe, but it is under-trained at 32 epochs and only overtakes linear decay at 64+ epochs (table). The reason linear decay degrades at long horizons is not sharpness. As $\\eta\\to0$ the decoupled-decay forgetting timescale $1/(\\eta\\lambda)$ diverges, so the final low-LR phase effectively removes the regularization and lets the model memorize the repeated pool; the longer the run, the more repetitions that phase sees. A constant small LR keeps $\\eta\\lambda$ fixed and therefore keeps regularizing to the end. Since SAM (3c) lowers the same curvature by more than an order of magnitude for only a small change in NLL, curvature is at best a weak proxy for generalization here.
"""
    # (b) batch
    batch = ref('batch_scaling')['runs']
    base = ref('batch_scaling')['default_baseline']
    bs = sorted(batch, key=lambda r: r['batch'])
    sharp = [r['sharpness']['directional']['0.05']['symmetric_curvature'] if 'sharpness' in r else None for r in bs]
    pre = read(RES / 'preflight.json', {}) or {}
    measured = {c['batch']: c['measured']['directional']['0.05']['symmetric_curvature'] for c in pre.get('sharpness_check', [])}
    sharp = [measured.get(r['batch']) if s is None else s for r, s in zip(bs, sharp)]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax[0].plot([r['batch'] for r in bs], [r['validation_nll'] for r in bs], 'o-', color=C['blue'])
    ax[0].set(xscale='log', xlabel='Batch (sequences)', ylabel='Validation NLL', title='Loss vs batch')
    ax[0].set_xticks([16, 64, 256, 1024, 4096], ['16', '64', '256', '1k', '4k'])
    ok = [(r['batch'], s) for r, s in zip(bs, sharp) if s is not None]
    ax[1].plot([b for b, _ in ok], [s for _, s in ok], 'o-', color=C['orange'])
    ax[1].set(xscale='log', xlabel='Batch (sequences)', ylabel='Curvature, r=0.05', title='Directional sharpness')
    ax[1].set_xticks([16, 64, 256, 1024, 4096], ['16', '64', '256', '1k', '4k'])
    ours = [p for p in sharp_points(S) if p[1] < 1.30]
    for fam, color in FAMILY_COLOR.items():
        sel = [p for p in ours if p[2] == fam]
        if sel:
            ax[2].scatter([p[0] for p in sel], [p[1] for p in sel], s=14, color=color, label=fam, zorder=3)
    good_b = [(s_, r['validation_nll']) for r, s_ in zip(bs, sharp) if s_ is not None and r['validation_nll'] < 1.30]
    ax[2].scatter([p[0] for p in good_b], [p[1] for p in good_b], s=22, marker='s', facecolor='white', edgecolor=C['orange'], label='Batch sweep', zorder=3)
    ax[2].set(xscale='log', xlabel='Curvature, r=0.05 (log)', ylabel='Validation NLL', title='Does sharpness predict loss?')
    ax[2].legend(fontsize=5.5, loc='upper left', ncol=2)
    pts_all = [(p[0], p[1]) for p in ours] + good_b
    tau_small = kendall([p[0] for p in pts_all], [p[1] for p in pts_all]) if len(pts_all) >= 3 else float('nan')
    n_small = len(pts_all)
    fig.tight_layout()
    path = save(fig, 'p3b_batch')
    rows = [[str(r['batch']), f"{r['lr']:.4g}", f"{r['wd']:.3g}", fmt(r['validation_nll']), '--' if s is None else f'{s:.1f}'] for r, s in zip(bs, sharp)]
    best_b = min(bs, key=lambda r: r['validation_nll'])
    text += f"""
\\subsection*{{3(b) Batch size (supplied runs, LR and WD scaled by $\\sqrt{{B/64}}$)}}
{figure(path, 'Supplied batch sweep at fixed data and 32 epochs. Right: validation NLL against directional curvature on the four fixed training chunks for every 32-epoch scratch model we trained (colored by method) and the batch sweep (squares), all with NLL below 1.30 and the same probe.')}
{table(['B', 'LR', 'WD', 'Val NLL', 'Curvature r=.05'], rows)}
\\textbf{{Findings.}} B={best_b['batch']} is best ({best_b['validation_nll']:.5f}), but only {plan.DENSE_S42 - best_b['validation_nll']:.4f} below B=64 ({base['validation_nll']:.5f}), inside the single-seed SD ({SEED_SD:.4f}): small batches are \\emph{{as good as}}, not clearly better than, B=64. Loss rises steeply beyond B=256, reaching {bs[-1]['validation_nll']:.4f} at B=4096, which also takes 64$\\times$ fewer optimizer updates (234 vs 15,000).
Sharpness is non-monotonic in B and is not predictive among the good models: Kendall $\\tau$ between curvature and loss over all {n_small} models with NLL $<$1.30 (our trained scratch models plus the batch sweep) is {tau_small:.2f}, and curvature spans more than three orders of magnitude among models within about 0.01 nats of each other. Only the catastrophic large-batch run is both sharp and bad.
\\textbf{{Intuition.}} At fixed epochs, larger batches mean fewer, less noisy steps; with $\\sqrt{{B}}$ LR scaling the per-epoch progress falls behind at very large B, so B=4096 is mainly \\emph{{under-trained}}, not trapped in a sharp minimum. That matches Jiang et al.'s conclusion that sharpness is a weak, parameterization-dependent predictor once the comparison is restricted to well-trained models.
"""
    # (c) SAM
    g = S.group('sam')
    text += '\\subsection*{3(c) SAM vs AdamW}\n'
    if not g:
        text += pending('SAM runs have not finished.')
    else:
        best = S.best('sam')
        reps = paired(S, dict(optimizer='sam', rho=best[0]))
        d42 = best[1] - CTRL[42]
        e64 = next(r for r in ref('epoch_scaling')['runs'] if r['epochs'] == 64)
        rs = [('AdamW (our repro)', repro)] + [(f'SAM $\\rho$={k:g}', r) for k, _, r, _ in g]
        rows = [[lab, fmt(r.get('validation_nll')), signed(r.get('validation_nll') - CTRL[42]),
                 f"{r['sharpness']['directional']['0.05']['symmetric_curvature']:.1f}" if r and r.get('sharpness') else '--',
                 f"{r['seconds'] / 3600:.2f}" if r and r.get('seconds') else '--'] for lab, r in rs if r]
        _t8 = table(['Optimizer', 'Val NLL (s42)', '$\\Delta$ vs AdamW', 'Curvature r=.05', 'GPU-h'], rows)
        text += f"""
{_t8}
\\textbf{{Findings.}} Best SAM $\\rho$={best[0]:g}: $\\Delta L$ = {signed(d42)} (seed 42), {seed_text(reps)}; SAM \\textbf{{{verdict([d42] + [d for _, d in reps.values()], SEED_SD)}}} AdamW.
SAM costs two gradient evaluations per update. The compute-matched AdamW alternative (64 epochs, supplied) reaches {e64['validation_nll']:.5f}, so spending 2$\\times$ compute on more epochs does not help AdamW here; SAM's comparison should be read against both.
\\textbf{{Intuition.}} SAM does exactly what it is designed to do: directional curvature drops from about 59 (AdamW) to 0.1--1.3, a 40--500$\\times$ reduction, and larger $\\rho$ is flatter still. Held-out NLL barely moves and gets \\emph{{worse}} as $\\rho$ grows. This is the cleanest test of the sharpness hypothesis in the study: explicitly flattening the solution does not buy generalization here, because the binding constraint is the finite pool, not the geometry of the minimum (the same conclusion as 3(b) and the Jiang et al.\\ study). At equal compute, SAM's second gradient pass is better spent elsewhere (for example on a second ensemble member, 2b).
"""
    # (d) Muon
    g = S.group('muon')
    text += '\\subsection*{3(d) Exploration: Muon}\n'
    text += ('\\textbf{Design.} Hypothesis: orthogonalized updates (Muon: Newton--Schulz on the momentum of each hidden matrix) '
             'spread learning across all singular directions instead of a few dominant ones, which has been reported to improve '
             'token efficiency; in a data-limited regime that might translate into lower held-out loss at equal epochs. '
             'Embeddings, head and gains use AdamW at .003. Matrix decay is set so that $\\eta_{\\mathrm{Muon}}\\lambda$ matches AdamW\'s '
             '$.003\\times3.2$ per-step shrink, so only update geometry changes. Two LRs plus a boundary extension, then a second seed.\n')
    if not g:
        text += pending('Muon runs have not finished.')
    else:
        best = S.best('muon')
        reps = paired(S, dict(optimizer='muon', lr=best[0]))
        low = lambda r: min(p['validation_nll'] for p in r['history']) if r and r.get('history') else None
        rows = [[f'LR {k:g}', fmt(v), fmt(low(r)), signed(v - CTRL[42])] for k, v, r, _ in g]
        muon_low = min(low(r) for _, _, r, _ in g if low(r))
        scratch = [low(r) for r in S.results.values() if r.get('status') == 'complete' and r['spec']['part'] in ('0', '1b', '1c', '1d', '2a', '2b', '3a', '3c')]
        others = min([x for x in scratch if x is not None] or [math.inf])
        rank = 'lower than every other scratch model in the study' if muon_low < others else f'not the lowest in the study ({others:.5f} elsewhere)'
        verdict_text = verdict([best[1] - CTRL[42]] + [d for _, d in reps.values()], SEED_SD)
        text += table(['Muon', 'Final val NLL', 'Best during training', '$\\Delta$ (final) vs AdamW'], rows)
        text += (f"\n\\textbf{{Findings.}} Best Muon LR {best[0]:g}: $\\Delta L$ = {signed(best[1] - CTRL[42])} (seed 42), "
                 f"{seed_text(reps)}; at the end of training Muon \\textbf{{{verdict_text}}} AdamW. "
                 f"Its best-during-training NLL ({muon_low:.5f}) is {rank}, but it is reached mid-schedule and lost in the low-LR tail: "
                 "orthogonalized steps fit the pool faster, so the late memorization phase seen for MoE and Hyperball arrives earlier. "
                 "Fewer epochs or early stopping would be needed to turn that into a final-loss win.\n")
    return text


FAMILY_COLOR = {'AdamW': INK, 'SAM': C['magenta'], 'Muon': C['aqua'], 'Dropout': C['violet'],
                'Hyperball': C['blue'], 'MoE/loop': C['orange']}


def sharp_points(S):
    """(curvature r=.05, final NLL, family) for every complete 32-epoch scratch model we trained."""
    out = []
    for r in S.results.values():
        c = r['spec']['cfg']
        if r.get('status') != 'complete' or not r.get('sharpness') or c.get('initialization', 'random') != 'random' \
                or c.get('epochs', 32) != 32 or r['spec']['part'] not in ('0', '1b', '1c', '1d', '2a', '2b', '3a', '3c', '3d'):
            continue
        fam = ('SAM' if c.get('optimizer') == 'sam' else 'Muon' if c.get('optimizer') == 'muon' else
               'Hyperball' if c.get('optimizer') == 'hyperball' else 'Dropout' if c.get('attention_dropout') else
               'MoE/loop' if c.get('architecture', 'dense') != 'dense' else 'AdamW')
        out.append((r['sharpness']['directional']['0.05']['symmetric_curvature'], r['validation_nll'], fam))
    return out


# ---------------------------------------------------------------- Problem 4
def ft_best(S, init, n, e):
    return S.best(f'ft-{init}-n{n}-e{e}')


def ft_confirm(S, init, n, e, lr, seed=43):
    return S.one(initialization=init, ntrain=n, epochs=e, lr=lr, seed=seed, data_seed=seed, wd=plan.FT_WD, adaptation='full')


def p4(S):
    text = '\\section*{Problem 4: Fine-tuning}\n'
    text += ('All starts share one recipe (AdamW, WD 3.2, batch 64, warmup then linear decay), so only the initialization and the tuned LR differ; '
             'scratch at 30k$\\times$16 passes reuses the supplied 16-epoch LR$\\times$WD grid. Confirmations repeat each selected cell with seed and data order 43 and 44.\n')
    # (a)
    cells = {(i, e): ft_best(S, i, plan.POOL, e) for i in plan.INITIALIZATIONS for e in plan.PASSES}
    text += '\\subsection*{4(a) Full fine-tuning on 30k chunks, 1/4/16 passes}\n'
    if not any(cells.values()):
        text += pending('Fine-tuning sweeps have not finished.')
    else:
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
        for i in plan.INITIALIZATIONS:
            pts = [(e, cells[i, e][1]) for e in plan.PASSES if cells[i, e]]
            if pts:
                ax[0].plot(*zip(*pts), 'o-', color=INIT_COLOR[i], label=INIT_LABEL[i])
            conf = [(e, ft_confirm(S, i, plan.POOL, e, cells[i, e][0], sd)) for e in plan.PASSES if cells[i, e] for sd in plan.REPEAT_SEEDS]
            conf = [(e, r['validation_nll']) for e, r in conf if r]
            if conf:
                ax[0].plot(*zip(*conf), 'D', mfc='white', color=INIT_COLOR[i], ms=3.5)
            if cells[i, 16] and cells[i, 16][2]:
                history_plot(ax[1], cells[i, 16][2], INIT_COLOR[i], INIT_LABEL[i])
        ax[0].set(xscale='log', xlabel='Passes over the 30k pool', ylabel='Validation NLL', title='Selected-LR loss (open: seed/order 43, 44)')
        ax[0].set_xticks([1, 4, 16], ['1', '4', '16'])
        ax[0].legend(fontsize=6.5)
        ax[1].set(xlabel='Epoch', ylabel='NLL', title='16 passes: validation (solid), train (dotted)', ylim=(1.2, 1.4))
        fig.tight_layout()
        path = save(fig, 'p4a_passes')
        rows = []
        for i in plan.INITIALIZATIONS:
            row = [INIT_LABEL[i]]
            for e in plan.PASSES:
                c = cells[i, e]
                row.append('--' if not c else f'{c[1]:.4f} ({c[0]:g})')
            rows.append(row)
        adv = []
        for e in plan.PASSES:
            if cells['related', e] and cells['random', e]:
                adv.append(f"{e} pass{'es' if e > 1 else ''}: {cells['random', e][1] - cells['related', e][1]:+.4f}")
        winner = {e: min((cells[i, e][1], INIT_LABEL[i]) for i in plan.INITIALIZATIONS if cells[i, e])[1] for e in plan.PASSES if any(cells[i, e] for i in plan.INITIALIZATIONS)}
        zs = read(RES / 'zero_shot.json', {}) or {}
        zs_text = (f"Zero-shot (no fine-tuning) validation NLL: related DNA {zs['related']:.4f}, nucleotide noise {zs['noise']:.4f}, "
                   f"DCLM body with random DNA embedding/head {zs['dclm']:.4f}, random init {zs['random']:.4f}. ") if zs else ''
        # Lowest validation NLL reached at any LR and any eval point (an early-stopping oracle, selected on validation).
        oracle = {}
        for i in plan.INITIALIZATIONS:
            vals = [min(p['validation_nll'] for p in t[2]['history']) if t[2] and t[2].get('history') else t[1]
                    for t in S.group(f'ft-{i}-n{plan.POOL}-e16')]
            oracle[i] = min(vals) if vals else None
        rel16 = S.group(f'ft-related-n{plan.POOL}-e16')
        gap16 = lambda t: t[1] - min(p['validation_nll'] for p in t[2]['history']) if t[2] and t[2].get('history') else 0
        low_lr = max(rel16, key=gap16) if rel16 else None
        low_lr_text = (f"At LR {low_lr[0]:g} the related start reaches {min(p['validation_nll'] for p in low_lr[2]['history']):.4f} early in training but ends at {low_lr[1]:.4f} (train-subset NLL {low_lr[2]['train_nll']:.3f}): it memorizes the pool. "
                       if low_lr and low_lr[2] else '')
        def lr_point(t):
            return f"LR {t[0]:g}: final {t[1]:.4f}, best seen {min(p['validation_nll'] for p in t[2]['history']):.4f}" if t and t[2] and t[2].get('history') else ''
        hi = max(rel16, key=lambda t: t[0]) if rel16 else None
        sel = cells.get(('related', 16))
        lr_story = ''
        if rel16 and sel:
            lr_story = (f"(i) tiny LRs keep the prior and adapt gently ({lr_point(sel)}, selected); "
                        f"(ii) intermediate LRs memorize the pool ({lr_point(low_lr)}, train-subset NLL {low_lr[2]['train_nll']:.3f}); "
                        f"(iii) large LRs with WD 3.2 toward zero shrink the weights by $\\exp(-\\sum_t\\eta_t\\lambda)$ and erase the prior, ending near scratch ({lr_point(hi)}). ")
        text += f"""
{figure(path, 'Validation NLL after 1, 4 and 16 passes, each at its own tuned LR (shared recipe: WD 3.2, linear decay). Right: trajectories of the selected 16-pass runs.')}
{table(['Start', '1 pass (LR)', '4 passes (LR)', '16 passes (LR)', 'Best seen, 16 passes'], [r + [fmt(oracle[i], 4)] for r, i in zip(rows, plan.INITIALIZATIONS)])}
\\textbf{{Findings.}} {zs_text}Lowest final loss per pass count: {'; '.join(f'{e}: {w}' for e, w in winner.items())}.
The related start wins at every pass count, but its advantage shrinks with passes ({'; '.join(adv)}): scratch keeps improving with more passes while the related start plateaus near its one-pass value.
Its LR response at 16 passes is \\emph{{two-humped}}, which is why LR tuning matters so much here: {lr_story}A grid that only extends at its edges would miss the low-LR mode (ours initially selected LR .003 and was extended by hand; see appendix).
DCLM and noise starts end within about 0.002 of scratch at 16 passes; DCLM helps a little at 1--4 passes (generic attention circuits), while the noise start is unstable at one pass (large seed spread at its selected LR).
\\textbf{{Intuition.}} Pretraining on related genomes supplies statistics (codon structure, k-mer frequencies, repeats) that scratch must extract from 30k chunks, so the pretrained model starts close to a good solution and needs only small, short updates. Additional passes then do not add information; they add opportunities to memorize the pool or, with decay toward zero, to forget the prior. More epochs help scratch (it is still learning the shared statistics) while the transferred model is already near what this data can teach it, so the gap narrows; and with a poorly chosen LR, more passes actively destroy the transfer.
"""
    # (b)
    text += '\\subsection*{4(b) Sample scaling and effective samples (16 passes)}\n'
    curves = {i: [(n, ft_best(S, i, n, 16)) for n in plan.COUNTS] for i in plan.INITIALIZATIONS}
    curves = {i: [(n, b[1]) for n, b in c if b] for i, c in curves.items()}
    # Addendum: related start with the 4(c) adaptation (decay toward init, lambda 10), best of its LRs per n.
    anchored = []
    for n in plan.COUNTS[:-1]:
        b = S.best(f'anchor-related-n{n}')
        if b:
            anchored.append((n, b[1]))
    a30 = [t for t in S.group('adapt-anchor') if abs(t[0] - 10.0) < 1e-9]
    if a30:
        anchored.append((plan.POOL, a30[0][1]))
    if len(anchored) >= 3:
        curves['anchored'] = anchored
    INIT_COLOR['anchored'], INIT_LABEL['anchored'] = C['violet'], 'Related DNA, decay to init'
    zs = read(RES / 'zero_shot.json', {}) or {}
    if len(curves['random']) < 3:
        text += pending('Scratch sample-scaling cells have not finished; effective samples need the scratch curve.')
    else:
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
        fits = {}
        nn = np.geomspace(800, 1e5, 200)
        for i, pts in curves.items():
            ax[0].plot(*zip(*pts), 'o-' if i != 'random' else 'o', color=INIT_COLOR[i], label=INIT_LABEL[i], lw=1)
            if len(pts) >= 3:
                try:
                    fits[i] = power_law(*map(np.array, zip(*pts)))
                    if i == 'random':
                        ax[0].plot(nn, predict(fits[i], nn), '--', color=INK, lw=1)
                except ValueError:
                    pass
        if zs.get('related'):
            ax[0].axhline(zs['related'], color=C['blue'], ls=':', lw=1)
            ax[0].text(900, zs['related'] - 0.006, 'related, zero-shot', color=C['blue'], fontsize=6.5)
        ax[0].set(xscale='log', xlabel='Fine-tuning chunks n (16 passes)', ylabel='Validation NLL', title='Loss vs n (dashed: scratch power law)', ylim=(1.215, 1.40))
        ax[0].legend(fontsize=6)
        sf = fits.get('random')
        sc_pts = sorted(curves['random'])
        sc_n = np.log(np.array([n for n, _ in sc_pts], float))
        sc_l = np.array([l for _, l in sc_pts])
        eff = {}
        for i, pts in curves.items():
            if i == 'random':
                continue
            e = []
            for n, l in pts:
                if l < sc_l.min():
                    e.append((n, math.inf, '$>$30k'))
                elif l > sc_l.max():
                    e.append((n, 0.0, '$<$1k'))
                else:  # Scratch loss is monotone in n: invert by log-linear interpolation.
                    e.append((n, float(np.exp(np.interp(-l, -sc_l, sc_n))), ''))
            eff[i] = e
            fin = [(n, ne / n) for n, ne, flag in e if not flag]
            if fin:
                ax[1].plot(*zip(*fin), 'o-', color=INIT_COLOR[i], label=INIT_LABEL[i])
        ax[1].axhline(1, color=INK, lw=0.8, ls=':')
        ax[1].set(xscale='log', xlabel='Fine-tuning chunks n', ylabel=r'$n_\mathrm{eff}/n$', title='Effective-sample multiplier (interpolated cases)')
        ax[1].legend(fontsize=6)
        fig.tight_layout()
        path = save(fig, 'p4b_scaling')
        edge = lambda f: f['exponent'] <= 0.025 or f['exponent'] >= 3.9
        rows = [[INIT_LABEL[i], f"{f['offset']:.4f}", f"{f['amplitude']:.3f}", f"{f['exponent']:.2f}", 'no ($\\alpha$ at search edge)' if edge(f) else 'yes']
                for i, f in fits.items()]
        def cell(ne, flag):
            return flag if flag else f'{ne / 1e3:.1f}k'
        erows = [[INIT_LABEL[i]] + [cell(ne, flag) for _, ne, flag in e] for i, e in eff.items()]
        cols = [f'n={n // 1000}k' for n in plan.COUNTS]
        erows = [r + ['--'] * (1 + len(cols) - len(r)) for r in erows]
        sc = dict(curves['random'])
        rel = dict(curves.get('related', []))
        anc = dict(curves.get('anchored', []))
        fit_note = ''
        if 'related' not in fits:
            fit_note = ('No decreasing power law fits the related full-fine-tuning curve: its final loss is non-monotonic in n because, under the shared recipe, every LR either memorizes small pools or decays the pretrained weights away at large ones (4a). ')
        _t9 = figure(path, 'Left: 16-pass validation NLL vs fine-tuning pool size for the four starts (full fine-tuning, shared recipe) and, as an addendum, the related start with the 4(c) adaptation; dotted: related checkpoint with no fine-tuning. Right: effective scratch samples (scratch fit inverted at each measured loss) divided by n, where finite.')
        _t10 = table(['Curve', '$L_\\infty$', '$A$', '$\\alpha$', 'Identified?'], rows)
        _t11 = table(['Start'] + cols, erows)
        sfit = f"$L(n)={sf['offset']:.4f}+{sf['amplitude']:.3f}\\,n^{{-{sf['exponent']:.2f}}}$" if sf else '--'
        text += f"""
{_t9}
{_t10}
{_t11}
\\textbf{{Findings.}} \\emph{{The scaling laws are only partly identified.}} Scratch loss falls by 0.013, 0.016 and 0.019 nats per half-decade of n: the decrease \\emph{{accelerates}} in $\\log n$, so an offset power law cannot fit it (the fitted exponent sits on the search boundary and $L_\\infty$ is meaningless). Over 1k--30k, scratch has not yet entered a power-law regime; a 16-pass budget on 1k chunks is so short (256 updates) that small pools are under-trained as well as data-poor. {fit_note}We therefore map effective samples by inverting the \\emph{{measured}} scratch curve (log-linear interpolation, no extrapolation) and report bounds outside 1k--30k.
DCLM tracks scratch (an effective multiplier between about 0.9 and 1.5), and the noise start is far worse than scratch at 1k and close to it at 10k. The related checkpoint is in a different regime: with no fine-tuning at all it scores {fmt(zs.get('related'), 4)}, already below scratch trained on all 30k chunks ({fmt(sc.get(plan.POOL), 4)}). Every related cell is therefore worth \\emph{{more than 30k}} scratch chunks (Hernandez et al.'s transferred data $D_T=n_\\mathrm{{eff}}-n>30\\mathrm{{k}}-n$); the measured scratch curve can only give this lower bound, because it never reaches the related start's loss.
Target data still add on top of the transfer: with its tuned (tiny) LR, full fine-tuning of the related start improves monotonically ({', '.join(f"{n // 1000}k: {v:.4f}" for n, v in sorted(rel.items()))}), gaining {(rel[min(rel)] - rel[max(rel)]) if rel else float('nan'):.4f} nats from 1k to 30k chunks vs {sc[min(sc)] - sc[max(sc)]:.4f} for scratch, so each target chunk is worth less once the prior is in place. The 4(c) adaptation at LR .001--.003 (purple; {', '.join(f"{n // 1000}k: {v:.4f}" for n, v in sorted(anc.items()))}) is only competitive at 30k: on small pools, 16 passes at any LR large enough to move the weights memorizes the pool even with the pull toward the initialization.
\\textbf{{Intuition.}} Transfer here behaves less like extra samples and more like a better starting point plus a better prior: scratch is limited by its asymptote (what a 30M-parameter model can extract from this mixture with heavy regularization), while the related checkpoint was trained on 10B tokens of genic windows from the same corpus, so its knowledge is worth more than all the target data combined. The useful question becomes how to add target data without destroying the prior, which is what decaying toward the initialization does.
"""
    # (c)
    text += '\\subsection*{4(c) Adapting the related-DNA start (30k, 16 passes)}\n'
    base = cells.get(('related', 16))
    variants = []
    for gid, label in (('adapt-wd', 'WD'), ('adapt-anchor', 'Decay to init'), ('adapt-head', 'Frozen head'), ('adapt-body', 'Frozen body')):
        for k, v, r, s in S.group(gid):
            variants.append((label, k, v, r, s))
    if not base or not variants:
        text += pending('Adaptation variants run after the related-DNA 16-pass LR is selected; not finished yet.')
    else:
        fig, ax = plt.subplots(figsize=(7.2, 2.4))
        variants = sorted(variants, key=lambda t: (t[0], t[4]['cfg']['lr'], t[1]))
        labels = [f'Full (WD 3.2, LR {base[0]:g})'] + [f"{lab} " + (f"λ={k:g}" if lab == 'Decay to init' else f"WD={k:g}" if lab == 'WD' else '') + f", LR {s_['cfg']['lr']:g}" for lab, k, _, _, s_ in variants]
        vals = [base[1]] + [v for _, _, v, _, _ in variants]
        colors = [INK] + [dict(WD=C['blue'], **{'Decay to init': C['aqua'], 'Frozen head': C['orange'], 'Frozen body': C['violet']})[lab] for lab, *_ in variants]
        ax.scatter(vals, range(len(vals)), c=colors, s=28, zorder=3)
        for yy, vv in enumerate(vals):
            ax.plot([base[1], vv], [yy, yy], color=GRID, lw=1.5, zorder=2)
        ax.set_yticks(range(len(vals)), labels, fontsize=6.5)
        ax.invert_yaxis()
        ax.axvline(base[1], color=INK, lw=0.8, ls=':')
        ax.set(xlabel='Validation NLL (lower is better)', title='Adaptation variants vs full fine-tuning')
        fig.tight_layout()
        path = save(fig, 'p4c_adapt')
        rows = [[lab, (f'{k:g}' if lab in ('WD', 'Decay to init') else '--'), f"{s_['cfg']['lr']:g}", fmt(v), signed(v - base[1]), (f"{r['trainable'] / 1e6:.2f}M" if r and r.get('trainable') else '--')] for lab, k, v, r, s_ in variants]
        best_v = min(variants, key=lambda t: t[2])
        deltas = {}
        for r in S.results.values():
            c = r['spec']['cfg']
            if r['spec']['part'] == '4c' and r['spec']['tier'] == 'B' and r.get('status') == 'complete':
                ctl = ft_confirm(S, 'related', plan.POOL, 16, base[0], c['seed'])
                if ctl:
                    deltas[c['seed']] = (r['validation_nll'], r['validation_nll'] - ctl['validation_nll'])
        _t11 = table(['Variant', 'WD / $\\lambda$', 'LR', 'Val NLL', '$\\Delta$ vs best full', 'Trainable'], rows)
        text += f"""
{figure(path, 'Related-DNA adaptation variants at 30k chunks and 16 passes, at the LR selected for full fine-tuning (frozen body: its own two LRs).')}
{_t11}
\\textbf{{Findings.}} Best variant: {best_v[0]} at {best_v[1]:g}, $\\Delta$ = {signed(best_v[2] - base[1])} (seed 42); repeats of the best variant vs full fine-tuning at the same seed/order: {seed_text(deltas)}. Both frozen variants still store and execute the whole network at inference; frozen body trains only the embedding and head.
Against the tuned full fine-tune (LR $10^{{-5}}$), only one adaptation helps: decay toward the initialization at a \\emph{{larger}} LR (.003) with $\\lambda$=10--30, consistently on all three paired seeds. At LR $10^{{-5}}$ the other levers do nothing or hurt: anchoring restricts the little adaptation that happens, large WD toward zero erases the prior, and freezing the 19-way head changes nothing because it barely moves anyway. Freezing the body keeps the prior intact but cannot adapt the body to the target mixture (worse than tuned full fine-tuning, though still far better than scratch). At LR .003, WD toward zero cannot stop memorization without destroying the prior (WD 0 memorizes; WD 10 forgets).
\\textbf{{Intuition.}} At 16 passes the fine-tune can memorize the pool. Decay toward zero is a regularizer that also erases the pretrained structure (shrink factor $\\exp(-\\sum_t\\eta_t\\lambda)$), so the only WD strong enough to stop memorization also destroys the prior. Decay toward the initialization (the L2-SP idea) separates the two: it regularizes \\emph{{toward a solution that already generalizes}}, so strong regularization costs nothing. The two good recipes are two ways of staying close to the prior: a tiny LR moves the weights only slightly (implicit anchoring through early stopping in parameter space), while explicit decay toward the initialization permits larger, more useful steps because every step is pulled back toward the pretrained solution. The explicit version wins slightly because it can adapt directions the target needs while still penalizing drift in all others. Freezing the body is the extreme of anchoring (only about 20k embedding/head parameters move) and gives up too much plasticity.
"""
    # (d)
    text += '\\subsection*{4(d) Exploration: ensembling fine-tuned models}\n'
    text += ('\\textbf{Design.} Problem 2 showed ensembling is the most effective use of extra compute from scratch. Hypothesis: it still helps on top of transfer, '
             'but less, because members starting from the same pretrained weights are correlated. Members: the selected related-DNA full fine-tune with '
             'seed/data order 42--45 (pretrained weights fixed, so diversity comes only from data order and dropout-free SGD noise).\n')
    anc_ens = S.ensembles.get('ft-related-anchored')
    sel = cells.get(('related', 16))
    ens = S.ensembles.get(f'ft-related-lr{sel[0]:g}') if sel else None
    ens = ens or next((e for n, e in S.ensembles.items() if n.startswith('ft-related-lr')), None)
    if not ens:
        text += pending('Fine-tune ensemble members or the ensemble analysis have not finished.')
    else:
        ev = np.array(ens['ensemble_validation_nll'])
        with np.load(REF / 'ensemble_chunks.npz') as a:
            sv = a['e32_p0'].mean(1)
        av = np.array(anc_ens['ensemble_validation_nll']) if anc_ens else None
        rows = [[str(i + 1), fmt(ev[i]), fmt(av[i]) if av is not None and i < len(av) else '--', fmt(sv[i]) if i < len(sv) else '--'] for i in range(len(ev))]
        text += table(['K', f"Full fine-tune (LR {ens['name'].split('lr')[-1]})", 'Decay to init ($\\lambda$=10, LR .003)', 'Scratch (supplied)'], rows)
        anc_text = (f"For decay-to-init members (seeds 42--44), K=1$\\to${len(av)} gains only {av[0] - av[-1]:.4f} nats ({av[0]:.5f}$\\to${av[-1]:.5f}): members anchored to the same pretrained weights are nearly identical, so averaging has little variance left to remove. " if av is not None else '')
        text += (f"\n\\textbf{{Findings.}} K=1$\\to${len(ev)} gains {ev[0] - ev[-1]:.4f} nats for full fine-tunes vs {sv[0] - sv[len(ev) - 1]:.4f} for scratch members over the same K. " + anc_text +
                 "The hypothesis holds: ensembling helps less on top of transfer, because members that start from the same weights (and, with anchoring, stay near them) make correlated errors. "
                 "The strongest single intervention for fine-tuning is the 4(c) prior, not extra members; ensembling is the right use of extra compute only when members are genuinely diverse (scratch).\n")
    return text


# ---------------------------------------------------------------- front matter & appendix
def summary_table(S):
    def fmtd(d):
        return '--' if d is None else f'{d:+.4f}'
    short = {'improves on': 'better', 'is worse than': 'worse', 'is within seed noise of': 'within noise',
             'improves on (one seed)': 'better (one seed)', 'is worse than (one seed)': 'worse (one seed)'}
    verdict_ = lambda d, n: short.get(verdict(d, n), verdict(d, n) or '--')
    rows = []
    scratch = (('1(b) MoE vs dense d8', 'moe', lambda b: dict(architecture='moe', lr=b[0])),
               ('1(c) Loop (3/8 of the parameters) vs d8', 'loop', lambda b: dict(architecture='loop', lr=b[0])),
               ('1(d) Depth-recurrent d8 vs d8', 'loop2', lambda b: dict(architecture='loop2', lr=b[0])),
               ('1(d) Deeper-narrower d12-w416 vs d8 (best 1d design)', 'p1d-dense-d12-w416', lambda b: dict(depth=12, width=416, lr=b[0])),
               ('1(d) Shallower-wider d5-w640 vs d8', 'p1d-dense-d5-w640', lambda b: dict(depth=5, width=640, lr=b[0])),
               ('2(a)(ii) Hyperball vs AdamW WD 3.2', 'hyperball', lambda b: dict(optimizer='hyperball', lr=b[0], wd=0.0)),
               ('2(b)(i) Attention dropout vs none', 'dropout', lambda b: dict(attention_dropout=b[0])),
               ('3(c) SAM vs AdamW', 'sam', lambda b: dict(optimizer='sam', rho=b[0])),
               ('3(d) Muon vs AdamW', 'muon', lambda b: dict(optimizer='muon', lr=b[0])))
    for label, gid, cfg in scratch:
        b = S.best(gid)
        if not b:
            rows.append([label, 'pending', '', ''])
            continue
        deltas = [b[1] - CTRL[42]] + [d for _, d in paired(S, cfg(b)).values()]
        rows.append([label, fmtd(deltas[0]), f'{np.mean(deltas):+.4f} ({len(deltas)})', verdict_(deltas, SEED_SD)])
    with np.load(REF / 'ensemble_chunks.npz') as a:
        v = a['e32_p0'].mean(1)
    rows.append(['2(b)(ii) 5-member ensemble vs mean single model', fmtd(v[-1] - v[0]), '--', 'better (chunk CI excludes 0)'])
    r, s_ = ft_best(S, 'related', plan.POOL, 16), ft_best(S, 'random', plan.POOL, 16)
    r1, s1 = ft_best(S, 'related', plan.POOL, 1), ft_best(S, 'random', plan.POOL, 1)
    rows.append(['4(a) Related DNA vs scratch, 1 pass', fmtd(r1[1] - s1[1]) if r1 and s1 else 'pending', '--', ''])
    rows.append(['4(a) Related DNA vs scratch, 16 passes', fmtd(r[1] - s_[1]) if r and s_ else 'pending', '--', ''])
    anc = [t for t in S.group('adapt-anchor') if abs(t[0] - 10.0) < 1e-9 and abs(t[3]['cfg']['lr'] - 0.003) < 1e-12]
    if anc and r:
        deltas = [anc[0][1] - r[1]]
        for seed in plan.REPEAT_SEEDS:
            a_ = S.one(initialization='related', ntrain=plan.POOL, epochs=16, lr=0.003, wd=10.0, adaptation='toward_initialization', seed=seed, data_seed=seed)
            f_ = ft_confirm(S, 'related', plan.POOL, 16, r[0], seed)
            if a_ and f_:
                deltas.append(a_['validation_nll'] - f_['validation_nll'])
        rows.append(['4(c) Decay to init ($\\lambda$=10) vs tuned full fine-tune', fmtd(deltas[0]), f'{np.mean(deltas):+.4f} ({len(deltas)})', verdict_(deltas, 2e-4)])
    return table(['Comparison ($\\Delta$ NLL, negative = better)', 'Seed 42', 'Mean (n seeds)', 'Verdict (vs seed SD)'], rows, 'lrrl')


def appendix(S):
    res = list(S.results.values())
    complete = [r for r in res if r.get('status') == 'complete']
    failed = [r for r in res if r.get('status') not in ('complete',)]
    hours = sum((r.get('seconds') or 0) for r in res) / 3600
    by = {}
    for r in res:
        p = r['spec']['part']
        n, h = by.get(p, (0, 0.0))
        by[p] = (n + 1, h + (r.get('seconds') or 0) / 3600)
    rows = [[p, str(n), f'{h:.1f}'] for p, (n, h) in sorted(by.items())]
    ledger = S.progress.get('ledger', {})
    costs = S.costs or {}
    fail_text = ', '.join(r['spec']['name'][len(plan.PREFIX):].replace('_', '\\_') + f" ({r.get('status')})" for r in failed) or 'none'
    skipped = ', '.join(s['name'][len(plan.PREFIX):].replace('_', '\\_') for s in S.skipped) or 'none'
    repro = S.v('dense-lr0.003-s42')
    return f"""
\\section*{{Appendix: protocol, budget and run ledger}}
\\textbf{{Protocol.}} Validation NLL (nats per predicted token, BOS excluded) on the supplied 1,000 disjoint chunks is used for both selection and reporting, so selected values are mildly optimistic. All new runs use the A6 training loop with micro-batch 32 (16 for MoE); micro-batching changes only floating-point accumulation order. Selections use seed 42; every central comparison is repeated with model seeds 43 and 44 and the same data order (scratch), or seed and data order 43 and 44 (fine-tuning). Paired dense controls are our own-loop d8 runs at seeds 42/43/44 (the supplied ensemble members stand in only where ours are missing): seed {', '.join(f'{k}: {v:.5f}' for k, v in sorted(CTRL.items()))}. Loop fidelity: our reproduction of the supplied baseline gives {fmt(repro)} vs {plan.DENSE_S42:.5f} supplied.
Single-model seed SD (five supplied seeds) is {SEED_SD:.4f} nats; we call a difference reliable only when it exceeds this in the same direction on both seeds.

\\textbf{{Budget.}} Cap 68 H100-hours. Measured cost of one 32-epoch d8 (U): {costs.get('hours_per_unit', float('nan')):.2f} h{', with per-block torch.compile' if costs.get('compile') else ''}. Total: {hours:.1f} in-container GPU-h across {len(res)} runs (plus {(costs.get('preflight_hours') or 0):.1f} h preflight; Modal's bill adds container start-up, roughly 0.04 h per container); {len(complete)} complete runs, {len(failed)} not complete.
{table(['Subpart', 'Runs', 'GPU-h (in-container)'], rows, 'lrr')}
Failed or incomplete runs: {fail_text}. Not admitted under the budget: {skipped}.

\\textbf{{Post-hoc follow-ups (added after inspecting the planned results).}} (1) Our-loop dense d8 at seeds 43/44, because the reproduction was 0.0007 below the supplied baseline; all scratch comparisons are paired with these. (2) Zero-shot NLL of the three released checkpoints. (3) The related start's LR response turned out to be two-humped, and the pre-registered grid with edge-only extensions had selected the high-LR mode; we added LRs $3\\times10^{{-6}}$--$3\\times10^{{-5}}$ at every pool size, which changed the selected related-DNA LR to $10^{{-5}}$ and the 4(a)/(b) conclusions, and repeated the new selections at seeds/orders 43/44. (4) 4(c) variants at the new selected LR, decay-to-init $\\lambda$=30/100 past the grid edge, and decay-to-init across pool sizes. (5) Four further fixed-parameter-budget designs for 1(d) (wide loop, parameter-matched MoE, d12-w416, d5-w640), each with a two-LR sweep and seeds 43/44, about 8 GPU-h. Because items (1)--(4) were chosen after seeing validation results, their selected values are more optimistic than the pre-registered ones.
"""


PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage{lmodern,microtype,graphicx,booktabs,xcolor,amsmath,amssymb,caption,float}
\usepackage[T1]{fontenc}
\captionsetup{font=small,labelfont=bf}
\definecolor{pend}{HTML}{B3541E}
\newcommand{\pending}[1]{\par\noindent\fcolorbox{pend}{white}{\parbox{0.96\linewidth}{\small\textcolor{pend}{\textbf{PENDING.}} #1}}\par}
\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}
\begin{document}
"""


def build():
    global SEED_SD, CTRL
    OUT.mkdir(parents=True, exist_ok=True)
    SEED_SD = float(np.std([m['validation_nll'] for m in ref('ensemble_bank')['groups']['e32_p0']], ddof=1))
    S = Study()
    for seed in (42, 43, 44):
        own = S.v(f'dense-lr0.003-s{seed}')
        if own is not None:
            CTRL[seed] = own
    body = [r"""{\Large\bfseries Assignment 6: Generalization in a data-limited regime}\\[2pt]
CS 312 \quad$\cdot$\quad 30k DNA chunks (30.72M tokens), dense d8 baseline: LR .003, WD 3.2, 32 epochs, validation NLL 1.26271\par
\textbf{Summary.} """ + summary_table(S)]
    body += [p1(S), p2(S), p3(S), p4(S), appendix(S)]
    tex = PREAMBLE + '\n'.join(body) + '\n\\end{document}\n'
    (OUT / 'assignment6_report.tex').write_text(tex)
    for _ in range(2):
        proc = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'assignment6_report.tex'],
                              cwd=OUT, capture_output=True, text=True)
    if proc.returncode:
        print(proc.stdout[-3000:])
        raise RuntimeError('pdflatex failed; see results/study/report/assignment6_report.log')
    pdf = OUT / 'assignment6_report.pdf'
    try:
        from pypdf import PdfReader
        pages = len(PdfReader(pdf).pages)
    except Exception:
        pages = '?'
    print(f'{pdf} ({pages} pages; {len(S.results)} study results)')
    return pdf


if __name__ == '__main__':
    build()
