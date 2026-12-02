"""Frozen A6 run matrix: what is trained, why, in which order, and at what estimated cost.

Pure Python (no torch), so it runs locally and inside the Modal coordinator alike.

    python -m experiments.a6_generalization.assignment_plan            # budget table
    python -m experiments.a6_generalization.assignment_plan --hours 0.8  # with measured U

Cost unit U = one dense d8, 32 epochs over 30k chunks (983M token exposures) on one H100.
Every spec carries `units`: (epochs * ntrain / 960k) x a per-family multiplier. Preflight
replaces the multipliers and U with measured throughput before anything is admitted.

Wave 1 specs are fixed up front. Wave 2+ specs are DERIVED by `derive(results)` once the
groups they depend on are settled (all members finished, no LR-boundary extension due).
The derivation rules are deterministic code, listed in `DERIVATIONS`, so nothing open-ended
is ever launched: the full possible set is enumerable before launch (see `simulate`).

Tiers (admission priority if the measured budget is short):
  A  prescribed seed-42 comparison or selection run (mechanical)
  B  second-seed confirmation of a central comparison (mechanical)
  C  exploration / optional (1d, 3a extra schedules, 3d, 4d)
  D  one-step LR-boundary extension when a selected LR sits on a grid edge
"""

import json
import math
from collections import defaultdict

PREFIX = 'a6-'
POOL = 30000
UNIT_SEQUENCES = 32 * POOL  # 960k sequence exposures = 983.04M tokens = 1 U.

# First-guess cost multipliers relative to dense AdamW at equal sequence exposure.
# MoE: A5 measured ~1.35x dense wall time. loop: 8 block applications (= d8).
# loop2: 14 applications. SAM: two forward/backward passes. Hyperball/Muon: Python
# per-tensor optimizer loop. frozen_body: no weight gradients for the body.
FAMILY = dict(dense=1.0, moe=1.35, loop=1.0, loop2=1.75, sam=2.0, hyperball=1.1, muon=1.1,
              frozen_body=0.8, moe_small=1.0)
STARTUP_HOURS = 0.04  # Image start, volume mount, data/checkpoint load, per container.

# LR ladders for one-step boundary extensions (half-decade spacing as in the grids).
LADDER = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)

# Fine-tuning LR grids (P4). WD is held at the course recipe (3.2) for every start so
# that only the initialization and LR differ; P4(c) then tunes WD for related DNA.
FT_LRS = dict(related=(1e-4, 3e-4, 1e-3, 3e-3), dclm=(3e-4, 1e-3, 3e-3, 1e-2),
              noise=(1e-3, 3e-3, 1e-2), random=(1e-3, 3e-3, 1e-2))
FT_WD = 3.2
INITIALIZATIONS = ('random', 'related', 'dclm', 'noise')
PASSES = (1, 4, 16)
COUNTS = (1000, 3000, 10000, 30000)

# Supplied measurements that stand in for runs (never retrained).
SUPPLIED = {
    # Scratch at 30k x 16 passes, WD 3.2, from references/lr_wd_runs.json (seed 42).
    'ft-random-n30000-e16-lr0.001': 1.2636801,
    'ft-random-n30000-e16-lr0.003': 1.2648392,
    'ft-random-n30000-e16-lr0.01': 1.2801729,
}
DENSE_S42 = 1.2627138263769448  # checkpoints/baseline_d8_e32_s42.pt
DENSE_S43 = 1.262947488302365   # supplied ensemble member, seed 43, same data order
DENSE = {42: DENSE_S42, 43: DENSE_S43, 44: 1.2611677702590822}  # Paired dense controls by model seed.
REPEAT_SEEDS = (43, 44)


def family(cfg):
    if cfg.get('optimizer') in ('sam', 'hyperball', 'muon'):
        return cfg['optimizer']
    if cfg.get('adaptation') == 'frozen_body':
        return 'frozen_body'
    return cfg.get('architecture', 'dense')


def units(cfg, multipliers=FAMILY):
    exposure = cfg.get('epochs', 32) * cfg.get('ntrain', POOL) / UNIT_SEQUENCES
    return exposure * multipliers[family(cfg)]


def spec(name, part, tier, group=None, logits=False, note='', **cfg):
    cfg.setdefault('micro_batch', 16 if cfg.get('architecture') in ('moe', 'moe_small') else 32)
    cfg['name'] = PREFIX + name
    return dict(name=PREFIX + name, part=part, tier=tier, group=group, logits=logits,
                note=note, cfg=cfg, units=units(cfg))


def ft_name(init, n, e, lr, wd=FT_WD, adaptation='full', seed=42, data_seed=42):
    tail = '' if (wd, adaptation) == (FT_WD, 'full') else f'-wd{wd:g}-{adaptation}'
    reps = '' if (seed, data_seed) == (42, 42) else f'-s{seed}d{data_seed}'
    return f'ft-{init}-n{n}-e{e}-lr{lr:g}{tail}{reps}'


def ft(init, n, e, lr, part, tier, group, wd=FT_WD, adaptation='full', seed=42, data_seed=42,
       logits=None, note=''):
    if logits is None:
        logits = n == POOL and e == 16 and init == 'related'
    return spec(ft_name(init, n, e, lr, wd, adaptation, seed, data_seed), part, tier, group,
                logits=logits, note=note, initialization=init, ntrain=n, epochs=e, lr=lr, wd=wd,
                adaptation=adaptation, seed=seed, data_seed=data_seed)


# ---------------------------------------------------------------- wave 1 (fixed)
def wave1():
    out = []
    add = out.append
    # Loop-fidelity control: our loop must reproduce the supplied 1.26271 before we pair
    # new methods against supplied references. Its logits also join ensemble checks.
    add(spec('dense-lr0.003-s42', '0', 'A', 'repro', logits=True,
             note='Reproduce supplied baseline_d8_e32_s42 with the A6 loop.'))
    for lr in (0.001, 0.003, 0.01):
        add(spec(f'moe-lr{lr:g}-s42', '1b', 'A', 'moe', architecture='moe', lr=lr))
        add(spec(f'loop-lr{lr:g}-s42', '1c', 'A', 'loop', architecture='loop', lr=lr))
    for lr in (0.001, 0.003):
        add(spec(f'loop2-lr{lr:g}-s42', '1d', 'C', 'loop2', architecture='loop2', lr=lr,
                 note='Exploration: d8 parameters, middle six blocks applied twice.'))
    for lr in (0.003, 0.01, 0.03):
        add(spec(f'hyperball-lr{lr:g}-s42', '2a', 'A', 'hyperball', optimizer='hyperball',
                 lr=lr, wd=0.0))
    for p in (0.05, 0.15, 0.25):
        add(spec(f'dropout-p{p:g}-s42', '2b', 'A', 'dropout', logits=True, attention_dropout=p))
    for rho in (0.01, 0.02, 0.05, 0.1):
        add(spec(f'sam-rho{rho:g}-s42', '3c', 'A', 'sam', optimizer='sam', rho=rho))
    for lr in (0.01, 0.03):
        add(spec(f'muon-lr{lr:g}-s42', '3d', 'C', 'muon', optimizer='muon', lr=lr,
                 note='Exploration: Muon hidden matrices, decay matched to AdamW shrink.'))
    for lr in (0.000333, 0.003):
        add(spec(f'constant-e32-lr{lr:g}-s42', '3a', 'C', None, schedule='constant', lr=lr,
                 note='Optional: constant-LR checkpoint for sharpness vs the linear repro.'))
    for init in INITIALIZATIONS:
        for e in PASSES:
            for lr in FT_LRS[init]:
                if init == 'random' and e == 16:
                    continue  # Supplied 16-epoch grid at WD 3.2 (SUPPLIED).
                add(ft(init, POOL, e, lr, '4a', 'A', f'ft-{init}-n{POOL}-e{e}'))
        for n in COUNTS[:-1]:
            for lr in FT_LRS[init]:
                add(ft(init, n, 16, lr, '4b', 'A', f'ft-{init}-n{n}-e16'))
    return out


# ---------------------------------------------------------------- selection helpers
def group_key(s):
    """The quantity a group varies (and selects over)."""
    c = s['cfg']
    if s['group'] == 'dropout':
        return c['attention_dropout']
    if s['group'] == 'sam':
        return c['rho']
    if s['group'] in ('adapt-wd', 'adapt-anchor'):
        return c['wd']
    return c.get('lr', 0.003)


EXTENDABLE = {'hyperball', 'muon'} | {f'ft-{i}-n{n}-e{e}' for i in INITIALIZATIONS
                                       for n in COUNTS for e in PASSES}


def neighbour(value, direction):
    i = min(range(len(LADDER)), key=lambda j: abs(math.log(LADDER[j] / value)))
    j = i + direction
    return LADDER[j] if 0 <= j < len(LADDER) else None


def nll(r):
    v = r.get('validation_nll') if r else None
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def settle(group, members, results):
    """Return ('pending'|'extend'|'settled', best member or extension spec)."""
    finished = []
    for s in members:
        if s['name'][len(PREFIX):] in SUPPLIED:
            finished.append((SUPPLIED[s['name'][len(PREFIX):]], s))
            continue
        r = results.get(s['name'])
        if r is None or r.get('status') in (None, 'running', 'pending'):
            return 'pending', None
        if nll(r) is not None:
            finished.append((nll(r), s))
    if not finished:
        return 'failed', None
    best_value, best = min(finished, key=lambda t: t[0])
    if group in EXTENDABLE:
        values = sorted(group_key(s) for s in members)
        edge = -1 if group_key(best) == values[0] else 1 if group_key(best) == values[-1] else 0
        if edge:
            nxt = neighbour(group_key(best), edge)
            if nxt is not None and all(abs(group_key(s) / nxt - 1) > 1e-6 for s in members):
                return 'extend', extension(best, nxt)
    return 'settled', best


def extension(best, lr):
    c = dict(best['cfg'])
    if c.get('initialization', 'random') != 'random' or best['part'] in ('4a', '4b'):
        return ft(c['initialization'], c['ntrain'], c['epochs'], lr, best['part'], 'D',
                  best['group'], wd=c['wd'], adaptation=c['adaptation'])
    name = best['name'][len(PREFIX):].replace(f"lr{c['lr']:g}", f'lr{lr:g}')
    c.update(lr=lr)
    c.pop('name')
    return spec(name, best['part'], 'D', best['group'], best['logits'], 'LR-boundary extension', **c)


def repeat(best, seed, data_seed, tier='B', part=None, logits=None, suffix=None, group=None):
    c = dict(best['cfg'])
    c.pop('name')
    c.update(seed=seed, data_seed=data_seed)
    base = best['name'][len(PREFIX):]
    if c.get('initialization', 'random') != 'random' or best['part'] in ('4a', '4b'):
        return ft(c['initialization'], c['ntrain'], c['epochs'], c['lr'], part or best['part'],
                  tier, group, wd=c['wd'], adaptation=c['adaptation'], seed=seed,
                  data_seed=data_seed, logits=best['logits'] if logits is None else logits)
    name = (base.rsplit('-s42', 1)[0] if base.endswith('-s42') else base) + (suffix or f'-s{seed}')
    return spec(name, part or best['part'], tier, group,
                best['logits'] if logits is None else logits, **c)


def scratch_supplied_spec(lr):
    return ft('random', POOL, 16, lr, '4a', 'A', f'ft-random-n{POOL}-e16')


# ---------------------------------------------------------------- derived waves
def groups(specs):
    out = defaultdict(list)
    for s in specs:
        if s['group']:
            out[s['group']].append(s)
    for lr in FT_LRS['random']:
        out[f'ft-random-n{POOL}-e16'].append(scratch_supplied_spec(lr))
    return out


def derive(specs, results):
    """Specs that become launchable given current results. Idempotent: returns only new names."""
    known = {s['name'] for s in specs}
    new = []

    def push(s):
        if s and s['name'] not in known:
            known.add(s['name'])
            new.append(s)

    g = groups(specs)
    state = {k: settle(k, v, results) for k, v in g.items()}
    for k, (status, value) in state.items():
        if status == 'extend':
            push(value)

    def best(k):
        status, value = state.get(k, ('missing', None))
        return value if status == 'settled' else None

    # Loop fidelity: train our own seed-43 dense only if the loop is not faithful.
    repro = results.get(PREFIX + 'dense-lr0.003-s42')
    if nll(repro) is not None and abs(nll(repro) - DENSE_S42) > 0.0015:
        push(spec('dense-lr0.003-s43', '0', 'B', None, logits=True, seed=43,
                  note='Our-loop seed-43 control (repro deviated from the supplied baseline).'))
    # Scratch confirmations: model seed 43, same data order as the supplied seed-43 member.
    for k, tier in (('moe', 'B'), ('loop', 'B'), ('hyperball', 'B'), ('sam', 'B'),
                    ('loop2', 'C'), ('muon', 'C')):
        if best(k):
            for seed in REPEAT_SEEDS:
                push(repeat(best(k), seed, 42, tier))
    # Dropout: best NONZERO rate -> seed 43 confirmation + bank members 44-46 (logits) for 2b(iii).
    if best('dropout'):
        push(repeat(best('dropout'), 43, 42, 'B', logits=True))
        for seed in (44, 45, 46):
            push(repeat(best('dropout'), seed, 42, 'A', part='2b', logits=True))
    # Fine-tuning confirmations: vary data order AND seed (pretrained weights are fixed).
    for init in INITIALIZATIONS:
        for n in COUNTS:
            for e in PASSES if n == POOL else (16,):
                b = best(f'ft-{init}-n{n}-e{e}')
                if b:
                    for seed in REPEAT_SEEDS:
                        push(repeat(b, seed, seed, 'B'))
    # P4(c): adaptation variants at the related-DNA 30k x 16 selected LR.
    b = best(f'ft-related-n{POOL}-e16')
    if b:
        lr = b['cfg']['lr']
        for wd in (0.0, 0.32, 1.0, 10.0):
            push(ft('related', POOL, 16, lr, '4c', 'A', 'adapt-wd', wd=wd))
        for wd in (1.0, 3.2, 10.0):
            push(ft('related', POOL, 16, lr, '4c', 'A', 'adapt-anchor', wd=wd,
                    adaptation='toward_initialization'))
        push(ft('related', POOL, 16, lr, '4c', 'A', 'adapt-head', adaptation='frozen_head'))
        for blr in (1e-3, 1e-2):
            push(ft('related', POOL, 16, blr, '4c', 'A', 'adapt-body', adaptation='frozen_body'))
        # P4(d): data-order ensemble of the full fine-tune (with seeds 42 and 43 -> K = 4).
        for seed in (44, 45):
            push(ft('related', POOL, 16, lr, '4d', 'C', None, seed=seed, data_seed=seed,
                    logits=True))
        # Confirm the best adaptation variant once all four families have finished.
        families = ('adapt-wd', 'adapt-anchor', 'adapt-head', 'adapt-body')
        variant = [settle(f, g2, results) for f, g2 in groups(specs + new).items() if f in families]
        if len(variant) == 4 and all(st == 'settled' for st, _ in variant):
            winner = min((v for _, v in variant), key=lambda s: nll(results.get(s['name'])) or 9)
            for seed in REPEAT_SEEDS:
                push(repeat(winner, seed, seed, 'B', part='4c'))
    return new


def summary(specs, hours_per_unit=1.0):
    rows = defaultdict(lambda: [0, 0.0])
    for s in specs:
        r = rows[(s['part'], s['tier'])]
        r[0] += 1
        r[1] += s['units']
    return {f'{p}/{t}': dict(runs=n, units=round(u, 2), gpu_hours=round(u * hours_per_unit + n * STARTUP_HOURS, 1))
            for (p, t), (n, u) in sorted(rows.items())}


def simulate(edge=False):
    """Run the derivation rules on fake results. edge=False: every group's optimum is
    interior (typical). edge=True: every optimum sits on a grid edge (worst case)."""
    specs = wave1()
    fake = {}

    def score(s, members):
        keys = sorted({group_key(m) for m in members})
        rank = keys.index(group_key(s))
        target = len(keys) - 1 if edge else (len(keys) - 1) / 2
        return 1.3 + 1e-3 * abs(rank - target)

    for _ in range(6):
        g = groups(specs)
        for k, members in g.items():
            for m in members:
                fake[m['name']] = dict(status='complete', validation_nll=score(m, members))
        for sp in specs:
            fake.setdefault(sp['name'], dict(status='complete', validation_nll=1.3))
        new = derive(specs, fake)
        if not new:
            break
        specs += new
    return specs


def report(specs, hours):
    u = sum(s['units'] for s in specs)
    return u, u * hours + len(specs) * STARTUP_HOURS


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--hours', type=float, default=1.0, help='Measured H100 hours per U.')
    parser.add_argument('--table', action='store_true', help='Per-subpart/tier table.')
    args = parser.parse_args()
    w1, typical, worst = wave1(), simulate(False), simulate(True)
    for label, specs in (('wave 1', w1), ('typical total', typical), ('worst case', worst)):
        u, h = report(specs, args.hours)
        print(f'{label:14s} runs={len(specs):3d} units={u:6.2f} GPU-h={h:5.1f} at {args.hours} h/U')
    for label, specs in (('typical', typical), ('worst', worst)):
        by_tier = defaultdict(float)
        for s in specs:
            by_tier[s['tier']] += s['units']
        print(f'{label} units by tier:', {k: round(v, 2) for k, v in sorted(by_tier.items())})
    if args.table:
        for k, v in summary(typical, args.hours).items():
            print(f'{k:6s} runs={v["runs"]:3d} units={v["units"]:6.2f} GPU-h={v["gpu_hours"]:5.1f}')
