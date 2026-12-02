"""Detached A6 study on Modal: preflight timing, budgeted launch, dependency-resolving collector.

From the repository root:
    .venv/bin/python -m experiments.a6_generalization.run_assignment --preflight   # ~0.3 GPU-h
    .venv/bin/python -m experiments.a6_generalization.run_assignment --launch      # wave 1 + coordinator
    .venv/bin/python -m experiments.a6_generalization.run_assignment --status
    .venv/bin/python -m experiments.a6_generalization.run_assignment --collect     # pull JSON/NPZ results
    .venv/bin/python -m experiments.a6_generalization.report_assignment            # rebuild the PDF

The coordinator (CPU) launches derived runs (confirmations, dropout bank, P4c/d) as their
selection groups settle, only within the GPU-hour cap, and runs the ensemble analyses.
results/study/jobs.json prevents duplicate launches; every training result is a durable JSON.
"""
import argparse
import io
import json
import math
import os
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault('DL_ALCHEMY_MODAL_ENVIRONMENT', 'cs312-lizx')
import modal  # noqa: E402
from modal_utils import build_image, VOLUME_MOUNTS, user_volume, MODAL_ENVIRONMENT  # noqa: E402
from . import assignment_plan as plan  # noqa: E402

LOCAL = Path(__file__).resolve().parent / 'results' / 'study'
REMOTE = Path('/root/data/a6-study-v1')
CKPTS = Path('/root/data/ckpts/a6')
SHARED = Path('/root/shared_data/a6_generalization/v1')
CAP_HOURS = 68.0
# Admission ceilings on (spent + committed + new) GPU-hours by tier.
CEILING = dict(A=66.0, B=66.0, D=63.0, C=61.0)
# Exploration/optional runs dropped first (in this order) if the projection exceeds CEILING['C'].
TRIM_ORDER = ('constant-e32-lr0.003-s42', 'constant-e32-lr0.000333-s42', 'loop2-lr0.001-s42')
BUNDLE_UNITS = 0.6  # Pack runs smaller than this into shared containers.

app = modal.App('a6-generalization-study', include_source=False)
image = build_image()


def write(path, value):
    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


# ---------------------------------------------------------------- GPU-side helpers
def sharpness(model, ids, radii=(0.01, 0.05, 0.1)):
    """Supplied probe (p3_optimization.directional_sharpness) at several radii, keeping L+ and L-.

    symmetric_curvature = (L+ + L- - 2 L0) / r^2 along g/||g||, matching batch_scaling.json.
    """
    import torch
    from .training import nll, autocast
    model.eval()
    params = [p for p in model.parameters()]
    for p in params:
        p.requires_grad_(True)
    saved = [p.detach().clone() for p in params]
    device = next(model.parameters()).device
    ids = torch.as_tensor(ids, dtype=torch.long, device=device)

    def objective():
        with autocast(device):
            return nll(model(ids), ids)
    with torch.enable_grad():
        base = objective()
        grads = torch.autograd.grad(base, params, allow_unused=True)
    grads = [torch.zeros_like(p) if g is None else g for p, g in zip(params, grads)]
    norm = torch.stack([g.float().norm() for g in grads]).norm().clamp_min(1e-12)
    out = dict(base=float(base), gradient_norm=float(norm),
               parameter_norm=float(torch.stack([p.float().norm() for p in saved]).norm()),
               probe='First four fixed training chunks, eval mode, token-mean NLL', directional={})
    try:
        for r in radii:
            losses = {}
            with torch.no_grad():
                for sign in (-1, 1):
                    for p, value, g in zip(params, saved, grads):
                        p.copy_(value + sign * r * g / norm)
                    losses[sign] = float(objective())
            out['directional'][str(r)] = dict(
                loss_plus=losses[1], loss_minus=losses[-1],
                max_loss_increase=max(losses.values()) - float(base),
                symmetric_curvature=(losses[1] + losses[-1] - 2 * float(base)) / r ** 2)
    finally:
        with torch.no_grad():
            for p, value in zip(params, saved):
                p.copy_(value)
    return out


def load_trained(cfg, path):
    import torch
    from . import models
    model = models.build(cfg).cuda()
    state = torch.load(path, map_location='cpu', weights_only=False)['model']
    model.load_state_dict(state)
    return model.eval()


def postprocess(cfg, spec, out):
    """Parameter counts, sharpness probe, optional validation logits (float32 .npy)."""
    import numpy as np
    from .common import data
    from .training import evaluate
    model = load_trained(replace(cfg, compile=False), out / 'model.pt')
    unique = {id(p): p for p in model.parameters()}
    extra = dict(parameters=sum(p.numel() for p in unique.values()),
                 trainable=sum(p.numel() for p in unique.values() if p.requires_grad),
                 block_applications=len(model.model.layers))
    train_rows, val = data(cfg)
    full = replace(cfg, ntrain=30000)
    probe_rows = data(full)[0][:4]  # Same four chunks for every model.
    extra['sharpness'] = sharpness(model, np.array(probe_rows))
    model.eval()
    if spec.get('logits'):
        path = out / 'validation_logits.npy'
        arr = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                        shape=(len(val), cfg.context - 1, 19))
        extra['logit_validation_nll'] = evaluate(model, val, predictions=arr)
        arr.flush()
        del arr
        extra['validation_logits'] = str(path)
    return extra


def run_spec(spec, options):
    import torch
    from .common import Config
    from .training import train
    dest = REMOTE / 'training' / f"{spec['name']}.json"
    if dest.exists():
        return read(dest)
    fam = plan.family(spec['cfg'])
    cfg = Config(**spec['cfg'])
    cfg = replace(cfg, compile=bool(options.get('compile')) and fam not in ('moe', 'moe_small'))
    out = CKPTS / spec['name']
    start = time.time()
    status, failure, history = 'complete', None, []
    try:
        if (out / 'model.pt').exists():
            history = json.loads((out / 'history.json').read_text())
        else:
            history = train(cfg, output=out)
    except Exception as exc:
        text = f'{type(exc).__name__}: {exc}'
        status = 'nonfinite' if isinstance(exc, FloatingPointError) or 'nonfinite' in text.lower() else 'error'
        failure = dict(message=text, traceback=traceback.format_exc())
    finally:
        user_volume.commit()
    last = history[-1] if history else {}
    result = dict(spec=spec, config=asdict(cfg), status=status, history=history,
                  validation_nll=last.get('validation_nll') if status == 'complete' else None,
                  train_nll=last.get('train_nll'), seconds=time.time() - start,
                  family=fam, gpu=torch.cuda.get_device_name(0), failure=failure)
    write(dest, result)
    user_volume.commit()
    if status == 'complete':
        try:
            result.update(postprocess(cfg, spec, out))
        except Exception:
            result['postprocess_error'] = traceback.format_exc()
        result['seconds'] = time.time() - start
        write(dest, result)
        user_volume.commit()
    torch.cuda.empty_cache()
    return result


@app.function(image=image, volumes=VOLUME_MOUNTS, gpu='H100', cpu=8, memory=65536,
              max_containers=12, timeout=12 * 3600, retries=modal.Retries(max_retries=1))
def train_bundle(specs, options):
    return [run_spec(s, options) for s in specs]


@app.function(image=image, volumes=VOLUME_MOUNTS, gpu='H100', cpu=8, memory=65536, timeout=3600)
def preflight():
    """Unit tests, supplied-probe check, per-family throughput, and one end-to-end run."""
    import unittest
    from unittest import mock
    import numpy as np
    import torch
    from . import training
    from .common import Config, data, json_file
    torch.set_num_threads(4)
    report = dict(started=time.time())
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.defaultTestLoader.discover('tests', pattern='test_a6_*.py'))
    report.update(tests_passed=result.wasSuccessful(), tests_run=result.testsRun, test_log=stream.getvalue())
    # 1) Our probe reproduces the supplied batch-scaling sharpness numbers.
    batch = json_file('references/batch_scaling.json')
    probe_rows = np.array(data(Config())[0][:4])
    checks = []
    for row in batch['runs']:
        # All five: validates the probe where supplied numbers exist, fills B=64 where they do not.
        cfg = Config(depth=row['depth'], width=row['width'], seed=row['seed'])
        model = load_trained(cfg, SHARED / row['checkpoint'])
        mine = sharpness(model, probe_rows)
        sup = row.get('sharpness') or {}
        checks.append(dict(batch=row['batch'], supplied=sup.get('directional'), supplied_base=sup.get('base'),
                           measured=mine))
    report['sharpness_check'] = checks
    # 2) Throughput: 48 optimizer updates per family, evaluation stubbed out.
    timing = {}
    variants = {
        'dense-m8': dict(micro_batch=8), 'dense': dict(), 'dense-compile': dict(compile=True),
        'moe': dict(architecture='moe', micro_batch=16), 'loop': dict(architecture='loop'),
        'loop2': dict(architecture='loop2'), 'sam': dict(optimizer='sam'),
        'hyperball': dict(optimizer='hyperball', lr=0.01, wd=0.0), 'muon': dict(optimizer='muon', lr=0.01),
        'dropout': dict(attention_dropout=0.15),
        'frozen_body': dict(initialization='related', adaptation='frozen_body', lr=1e-3),
        'dclm': dict(initialization='dclm', lr=1e-3),
    }
    for key, over in variants.items():
        over = dict(micro_batch=32, **over) if 'micro_batch' not in over else over
        cfg = Config(name=f'timing-{key}', ntrain=64 * 48, epochs=1, **over)
        out = Path('/tmp/a6-timing') / key
        try:
            with mock.patch.object(training, 'evaluate', lambda *a, **k: 0.0):
                hist = training.train(cfg, output=out)
            t = {p['step']: p['seconds'] for p in hist}
            steps = sorted(t)
            mid = steps[len(steps) // 2]
            timing[key] = dict(seconds_per_step=(t[steps[-1]] - t[mid]) / (steps[-1] - mid),
                               first_seconds=t[steps[0]], status='complete')
        except Exception as exc:
            timing[key] = dict(status='error', failure=f'{type(exc).__name__}: {exc}',
                               traceback=traceback.format_exc())
    report['timing'] = timing
    # 3) Evaluation cost (1000 validation + 256 training chunks) and an end-to-end run.
    cfg = Config(name='preflight-e2e', ntrain=640, epochs=1, micro_batch=32)
    model = training.models.build(cfg).cuda()
    t0 = time.time()
    _, val = data(cfg)
    training.evaluate(model, val)
    training.evaluate(model, np.array(data(Config())[0][:256]))
    report['evaluation_seconds'] = time.time() - t0
    out = CKPTS / f'preflight-{int(time.time())}'
    try:
        hist = training.train(cfg, output=out)
        extra = postprocess(cfg, dict(logits=True), out)
        report['end_to_end'] = dict(status='complete', history=hist,
                                    **{k: v for k, v in extra.items() if k != 'validation_logits'})
    except Exception:
        report['end_to_end'] = dict(status='error', traceback=traceback.format_exc())
    report['seconds'] = time.time() - report['started']
    return report


@app.function(image=image, volumes=VOLUME_MOUNTS, cpu=4, memory=32768, timeout=3 * 3600)
def ensemble(name, members):
    """Probability-averaged ensembles over all member subsets, in chunk slices.

    members: list of logits paths (user volume or shared mount). Writes per-K chunk losses.
    """
    import numpy as np
    from .analysis import ensemble_losses
    user_volume.reload()
    labels = np.load(SHARED / 'splits/validation.npy', mmap_mode='r')[:, 1:1024].astype(np.int64)
    arrays = [np.load(p, mmap_mode='r') for p in members]
    rows = []
    for start in range(0, len(labels), 20):
        rows.append(ensemble_losses([a[start:start + 20] for a in arrays], labels[start:start + 20]))
    chunks = np.concatenate(rows, axis=1)
    (REMOTE / 'ensembles').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(REMOTE / 'ensembles' / f'{name}.npz', chunk_losses=chunks)
    value = dict(name=name, members=members, ensemble_validation_nll=chunks.mean(1).tolist(),
                 chunk_losses_file=f'ensembles/{name}.npz')
    write(REMOTE / 'ensembles' / f'{name}.json', value)
    user_volume.commit()
    return value


# ---------------------------------------------------------------- budget and bundling
def hours_for(spec, costs):
    """Projected GPU-hours for one run from preflight-measured costs."""
    mult = costs['multipliers'].get(plan.family(spec['cfg']), plan.FAMILY[plan.family(spec['cfg'])])
    exposure = spec['cfg'].get('epochs', 32) * spec['cfg'].get('ntrain', plan.POOL) / plan.UNIT_SEQUENCES
    return exposure * mult * costs['hours_per_unit'] + costs['eval_hours'] * mult


def bundles(specs, costs):
    big = [[s] for s in specs if s['units'] >= BUNDLE_UNITS]
    small = sorted((s for s in specs if s['units'] < BUNDLE_UNITS), key=lambda s: -s['units'])
    packed = []
    for s in small:
        for b in packed:
            if sum(x['units'] for x in b) + s['units'] <= BUNDLE_UNITS:
                b.append(s)
                break
        else:
            packed.append([s])
    out = big + packed
    # Longest first (LPT) shortens the makespan; SAM/loop2/MoE lead.
    return sorted(out, key=lambda b: -sum(hours_for(s, costs) for s in b))


def bundle_hours(bundle, costs):
    return plan.STARTUP_HOURS + sum(hours_for(s, costs) for s in bundle)


def ledger(jobs, results, costs):
    spent = costs.get('preflight_hours', 0.0)
    committed = 0.0
    for j in jobs:
        done = [results.get(n) for n in j['names']]
        if all(r is not None for r in done):
            spent += plan.STARTUP_HOURS + sum((r.get('seconds') or 0) / 3600 for r in done)
        else:
            committed += bundle_hours(j['specs'], costs)
    return dict(spent=spent, committed=committed, total=spent + committed, cap=CAP_HOURS)


def admit(new, jobs, results, costs):
    """Split derived specs into admitted/skipped under the per-tier ceilings (A, B, D, C order)."""
    book = ledger(jobs, results, costs)['total']
    admitted, skipped = [], []
    for s in sorted(new, key=lambda s: 'ABDC'.index(s['tier'])):
        h = hours_for(s, costs) + plan.STARTUP_HOURS
        if book + h <= CEILING[s['tier']]:
            admitted.append(s)
            book += h
        else:
            skipped.append(s)
    return admitted, skipped


# ---------------------------------------------------------------- coordinator
def load_results():
    user_volume.reload()
    out = {}
    for p in (REMOTE / 'training').glob('*.json'):
        try:
            r = json.loads(p.read_text())
            out[r['spec']['name']] = r
        except Exception:
            pass
    return out


@app.function(image=image, volumes=VOLUME_MOUNTS, cpu=2, memory=8192, timeout=24 * 3600)
def coordinator():
    state = read(REMOTE / 'state.json')
    costs, options = state['costs'], state['options']
    while True:
        jobs = read(REMOTE / 'jobs.json', [])
        specs = read(REMOTE / 'specs.json', [])
        skipped = read(REMOTE / 'skipped.json', [])
        # Collect finished calls; record infrastructure failures as results.
        for j in jobs:
            if j.get('done'):
                continue
            try:
                modal.FunctionCall.from_id(j['call_id']).get(timeout=0)
                j['done'] = True
            except TimeoutError:
                continue
            except Exception as exc:
                j['done'] = True
                for s in j['specs']:
                    path = REMOTE / 'training' / f"{s['name']}.json"
                    if not path.exists():
                        write(path, dict(spec=s, status='infrastructure_error', validation_nll=None,
                                         seconds=0, failure=dict(message=str(exc))))
        results = load_results()
        view = dict(results)
        for s in skipped:
            view.setdefault(s['name'], dict(spec=s, status='skipped', validation_nll=None))
        new = plan.derive(specs + skipped, view)
        if new:
            admitted, rejected = admit(new, jobs, results, costs)
            for b in bundles(admitted, costs):
                call = train_bundle.spawn(b, options)
                jobs.append(dict(call_id=call.object_id, names=[s['name'] for s in b], specs=b,
                                 wave='derived', at=time.time()))
            specs += admitted
            skipped += rejected
            write(REMOTE / 'specs.json', specs)
            write(REMOTE / 'skipped.json', skipped)
        write(REMOTE / 'jobs.json', jobs)
        # Ensembles: launch each once its members exist.
        launch_ensembles(results, specs)
        book = ledger(jobs, results, costs)
        pending = [j for j in jobs if not j.get('done')]
        write(REMOTE / 'progress.json', dict(updated_at=time.time(), jobs=len(jobs), pending=len(pending),
                                            runs=len(specs), finished=len(results),
                                            skipped=[s['name'] for s in skipped], ledger=book))
        user_volume.commit()
        if not pending and not new and ensembles_done(results, specs):
            return book
        time.sleep(60)


def ensemble_groups(results, specs):
    """name -> list of logits paths, only when every member finished with logits."""
    by = {s['name']: s for s in specs}
    out = {}
    d = [s for s in specs if s['group'] == 'dropout' or (s['part'] == '2b' and s['cfg'].get('attention_dropout'))]
    rates = {s['cfg']['attention_dropout'] for s in d if s['cfg'].get('seed', 42) != 42}
    for p in rates:
        members = sorted((s for s in d if s['cfg']['attention_dropout'] == p), key=lambda s: s['cfg'].get('seed', 42))
        if len(members) == 5:
            out[f'dropout-p{p:g}'] = [m['name'] for m in members]
    related = [s for s in specs if s['cfg'].get('initialization') == 'related' and s['cfg'].get('ntrain') == plan.POOL
               and s['cfg'].get('epochs') == 16 and s['cfg'].get('adaptation') == 'full' and s['cfg'].get('wd') == plan.FT_WD
               and s['part'] in ('4a', '4d') and s['cfg'].get('seed', 42) == s['cfg'].get('data_seed', 42)]
    lrs = {s['cfg']['lr'] for s in related if s['part'] == '4d'}
    for lr in lrs:
        members = sorted((s for s in related if s['cfg']['lr'] == lr), key=lambda s: s['cfg'].get('seed', 42))
        if len(members) >= 3:
            out[f'ft-related-lr{lr:g}'] = [m['name'] for m in members]
    anchored = sorted((s for s in specs if s['cfg'].get('adaptation') == 'toward_initialization' and s['cfg'].get('wd') == 10.0
                       and s['cfg'].get('ntrain') == plan.POOL and s['cfg'].get('epochs') == 16 and s['cfg'].get('lr') == 0.003),
                      key=lambda s: s['cfg'].get('seed', 42))
    if len(anchored) >= 3:
        out['ft-related-anchored'] = [m['name'] for m in anchored]
    paths = {}
    for k, names in out.items():
        rs = [results.get(n) for n in names]
        if all(r and r.get('validation_logits') for r in rs):
            paths[k] = [r['validation_logits'] for r in rs]
        elif all(r is not None for r in rs):
            paths[k] = None  # Some member failed: nothing to launch.
    return paths


def launch_ensembles(results, specs):
    done = read(REMOTE / 'ensemble_calls.json', {})
    for name, paths in ensemble_groups(results, specs).items():
        if paths and name not in done:
            done[name] = ensemble.spawn(name, paths).object_id
    write(REMOTE / 'ensemble_calls.json', done)


def ensembles_done(results, specs):
    calls = read(REMOTE / 'ensemble_calls.json', {})
    for name, call_id in calls.items():
        try:
            modal.FunctionCall.from_id(call_id).get(timeout=0)
        except TimeoutError:
            return False
        except Exception:
            pass
    return True


@app.function(image=image, volumes=VOLUME_MOUNTS, cpu=1, timeout=900)
def snapshot():
    user_volume.reload()
    files = {}
    for p in REMOTE.rglob('*'):
        if p.is_file() and p.suffix in ('.json', '.npz'):
            files[str(p.relative_to(REMOTE))] = p.read_bytes()
    return files


@app.function(image=image, volumes=VOLUME_MOUNTS, cpu=1, timeout=300)
def put_state(files):
    for name, value in files.items():
        write(REMOTE / name, value)
    user_volume.commit()


# ---------------------------------------------------------------- local entry points
def costs_from(pre):
    t = pre['timing']
    dense = t['dense']['seconds_per_step']
    compile_ok = t.get('dense-compile', {}).get('status') == 'complete'
    speedup = dense / t['dense-compile']['seconds_per_step'] if compile_ok else 1.0
    use_compile = speedup > 1.15
    steps = plan.UNIT_SEQUENCES / 64
    per_step = dense / speedup if use_compile else dense
    mult = {}
    for fam, key in (('dense', 'dense'), ('moe', 'moe'), ('loop', 'loop'), ('loop2', 'loop2'), ('sam', 'sam'),
                     ('hyperball', 'hyperball'), ('muon', 'muon'), ('frozen_body', 'frozen_body')):
        if t.get(key, {}).get('status') == 'complete':
            m = t[key]['seconds_per_step'] / dense
            # MoE is never compiled; others inherit the dense compile speedup.
            mult[fam] = m * (speedup if (use_compile and fam == 'moe') else 1.0)
    return dict(hours_per_unit=steps * per_step / 3600, multipliers=mult, compile=use_compile,
                compile_speedup=speedup, eval_hours=17 * pre['evaluation_seconds'] / 3600,
                preflight_hours=pre['seconds'] / 3600 + plan.STARTUP_HOURS)


def run_preflight():
    LOCAL.mkdir(parents=True, exist_ok=True)
    with modal.enable_output(), app.run(environment_name=MODAL_ENVIRONMENT):
        pre = preflight.remote()
    write(LOCAL / 'preflight.json', pre)
    print(pre['test_log'][-1500:])
    for key, v in pre['timing'].items():
        print(f"{key:14s} {v.get('status')} {v.get('seconds_per_step', float('nan')):.4f} s/step {v.get('failure', '')}")
    for c in pre['sharpness_check']:
        print('B', c['batch'], 'supplied r.05', (c['supplied'] or {}).get('0.05'), 'measured', c['measured']['directional']['0.05'])
    print('end-to-end:', pre['end_to_end'].get('status'), 'eval s:', round(pre['evaluation_seconds'], 1))
    if pre['tests_passed'] and all(v.get('status') == 'complete' for v in pre['timing'].values()):
        costs = costs_from(pre)
        write(LOCAL / 'costs.json', costs)
        projection(costs)
    else:
        print('Preflight had failures: fix before --launch.')


def projection(costs, trimmed=()):
    typical = [s for s in plan.simulate(False) if s['name'] not in trimmed]
    worst = [s for s in plan.simulate(True) if s['name'] not in trimmed]
    for label, specs in (('typical', typical), ('worst', worst)):
        h = costs['preflight_hours'] + sum(bundle_hours(b, costs) for b in bundles(specs, costs))
        print(f'{label:8s} runs={len(specs)} projected GPU-h={h:.1f} (cap {CAP_HOURS}); '
              f"U={costs['hours_per_unit']:.2f} h, compile={costs['compile']} x{costs['compile_speedup']:.2f}")
    return costs['preflight_hours'] + sum(bundle_hours(b, costs) for b in bundles(typical, costs))


def launch():
    if (LOCAL / 'jobs.json').exists():
        raise RuntimeError('jobs.json exists: the study is already launched. Use --status/--collect.')
    costs = read(LOCAL / 'costs.json')
    if not costs:
        raise RuntimeError('Run --preflight first (costs.json missing).')
    trimmed = []
    for name in TRIM_ORDER:
        if projection(costs, [plan.PREFIX + n for n in trimmed]) <= CEILING['C']:
            break
        trimmed.append(name)
    if projection(costs, [plan.PREFIX + n for n in trimmed]) > CEILING['A']:
        raise RuntimeError('Even the trimmed plan exceeds the cap; reduce grids before launching.')
    wave = plan.wave1()
    skipped = [s for s in wave if s['name'][len(plan.PREFIX):] in trimmed]
    wave = [s for s in wave if s not in skipped]
    options = dict(compile=costs['compile'])
    with modal.enable_output(), app.run(detach=True, environment_name=MODAL_ENVIRONMENT):
        put_state.remote({'state.json': dict(costs=costs, options=options, launched_at=time.time()),
                          'specs.json': wave, 'skipped.json': skipped, 'jobs.json': []})
        jobs = []
        for b in bundles(wave, costs):
            call = train_bundle.spawn(b, options)
            jobs.append(dict(call_id=call.object_id, names=[s['name'] for s in b], specs=b, wave=1, at=time.time()))
        put_state.remote({'jobs.json': jobs})
        write(LOCAL / 'jobs.json', jobs)
        call = coordinator.spawn()
        write(LOCAL / 'coordinator.json', dict(call_id=call.object_id, environment=MODAL_ENVIRONMENT,
                                               trimmed=trimmed, bundles=len(jobs), runs=len(wave)))
        print(f'Launched {len(wave)} runs in {len(jobs)} containers; trimmed {trimmed}; coordinator {call.object_id}')


def collect():
    with modal.enable_output(), app.run(environment_name=MODAL_ENVIRONMENT):
        files = snapshot.remote()
    for name, value in files.items():
        p = LOCAL / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(value)
    print('Collected', len(files), 'files into', LOCAL)


def status():
    collect()
    prog = read(LOCAL / 'progress.json', {})
    print(json.dumps(prog, indent=1))
    results = [read(p) for p in sorted((LOCAL / 'training').glob('*.json'))]
    bad = [r['spec']['name'] for r in results if r.get('status') != 'complete']
    print(f'{len(results)} results; not complete: {bad}')


@app.function(image=image, volumes=VOLUME_MOUNTS, gpu='H100', cpu=8, memory=65536, timeout=1800)
def zero_shot():
    """Validation NLL of each released initialization with no fine-tuning (DCLM: random DNA embedding/head)."""
    from .common import Config, data
    from .training import evaluate
    from . import models
    _, val = data(Config())
    out = {}
    for init in ('related', 'noise', 'dclm', 'random'):
        model = models.build(Config(initialization=init)).cuda()
        out[init] = evaluate(model, val)
    write(REMOTE / 'zero_shot.json', out)
    user_volume.commit()
    return out


def extra_specs():
    """Post-hoc follow-ups chosen after inspecting wave results (recorded as part of the study)."""
    out = [plan.spec(f'dense-lr0.003-s{seed}', '0', 'B', None, logits=True, seed=seed,
                     note='Own-loop paired dense control (repro was 0.0007 below the supplied baseline).')
           for seed in (43, 44)]
    for lam in (30.0, 100.0):
        out.append(plan.ft('related', plan.POOL, 16, 0.003, '4c', 'A', 'adapt-anchor', wd=lam,
                           adaptation='toward_initialization', note='Extend decay-to-init past the lambda=10 grid edge.'))
    # 4(b) addendum: related start with the 4(c) winner (decay toward init, lambda 10) at every pool size.
    for n in plan.COUNTS[:-1]:
        for lr in (0.001, 0.003):
            out.append(plan.ft('related', n, 16, lr, '4b', 'C', f'anchor-related-n{n}', wd=10.0,
                               adaptation='toward_initialization',
                               note='Sample scaling with the 4(c) adaptation (lambda=10 toward init).'))
    # The related start's LR response is two-humped (tiny LR keeps the prior, middle LRs memorize, high LRs
    # forget it); the edge rule never probed the tiny-LR side where the best was interior. Fill it in.
    for n, part in ((10000, '4b'), (plan.POOL, '4a')):
        for lr in (1e-5, 3e-5):
            out.append(plan.ft('related', n, 16, lr, part, 'D', f'ft-related-n{n}-e16',
                               note='Low-LR side of a two-humped LR response.'))
    for n in (1000, 3000):
        for lr in (1e-4, 3e-4):
            out.append(plan.ft('related', n, 16, lr, '4b', 'C', f'anchor-related-n{n}', wd=10.0,
                               adaptation='toward_initialization', note='Lower LRs for small pools.'))
    # LR 1e-5 became the related selection at every pool size: probe below it, repeat it, rebase 4(c)/(d) on it.
    for n in plan.COUNTS:
        part = '4a' if n == plan.POOL else '4b'
        out.append(plan.ft('related', n, 16, 3e-6, part, 'D', f'ft-related-n{n}-e16', note='Below the ladder edge.'))
        if n >= 10000:
            for seed in (43, 44):
                out.append(plan.ft('related', n, 16, 1e-5, part, 'B', None, seed=seed, data_seed=seed))
    out.append(plan.ft('related', plan.POOL, 16, 1e-5, '4d', 'C', None, seed=45, data_seed=45, logits=True))
    for wd in (0.0, 32.0):
        out.append(plan.ft('related', plan.POOL, 16, 1e-5, '4c', 'A', 'adapt-wd', wd=wd))
    for lam in (100.0, 1000.0):
        out.append(plan.ft('related', plan.POOL, 16, 1e-5, '4c', 'A', 'adapt-anchor', wd=lam, adaptation='toward_initialization'))
    out.append(plan.ft('related', plan.POOL, 16, 1e-5, '4c', 'A', 'adapt-head', adaptation='frozen_head'))
    return out


P1D = {  # name: config overrides (all about 30M stored parameters; dense d8 is the matched control)
    'loopwide-w832': dict(architecture='loop', width=832),
    'moesmall': dict(architecture='moe_small'),
    'dense-d12-w416': dict(depth=12, width=416),
    'dense-d5-w640': dict(depth=5, width=640),
}


def p1d_specs(results):
    """Stage 1: two-LR sweep per design. Stage 2 (once a design's sweep is done): seeds 43/44 at its best LR."""
    out = []
    for key, over in P1D.items():
        sweep = [plan.spec(f'p1d-{key}-lr{lr:g}-s42', '1d', 'C', f'p1d-{key}', lr=lr,
                           note='Fixed-parameter-budget architecture exploration.', **over) for lr in (0.001, 0.003)]
        out += sweep
        done = [results.get(s['name']) for s in sweep]
        if all(r and r.get('status') == 'complete' for r in done):
            best = min(zip(sweep, done), key=lambda t: t[1]['validation_nll'])[0]
            for seed in (43, 44):
                out.append(plan.spec(f"p1d-{key}-lr{best['cfg']['lr']:g}-s{seed}", '1d', 'C', None, seed=seed,
                                     lr=best['cfg']['lr'], **over))
    return out


def p1d():
    """Launch whatever P1(d) runs are due and missing (detached); rerun after the sweep to add the seeds."""
    collect()
    results = {p.stem: read(p) for p in (LOCAL / 'training').glob('*.json')}
    specs = read(LOCAL / 'specs.json')
    known = {s['name'] for s in specs}
    wanted = p1d_specs(results)
    new = [s for s in wanted if s['name'] not in known]
    inflight = set((read(LOCAL / 'p1d_calls.json') or {}).get('names', []))
    missing = [s for s in wanted if s['name'] not in results and s['name'] not in inflight]
    if not missing:
        print('Nothing to launch:', sum(s['name'] in results for s in wanted), 'of', len(wanted), 'P1(d) results present.')
        return
    costs = read(LOCAL / 'costs.json')
    with modal.enable_output(), app.run(detach=True, environment_name=MODAL_ENVIRONMENT):
        put_state.remote({'specs.json': specs + new})
        calls = [train_bundle.spawn([s], dict(compile=costs['compile'])).object_id for s in missing]
    prev = read(LOCAL / 'p1d_calls.json') or {}
    write(LOCAL / 'p1d_calls.json', dict(calls=prev.get('calls', []) + calls,
                                         names=prev.get('names', []) + [s['name'] for s in missing], at=time.time()))
    print(f'Launched {len(missing)} P1(d) runs (detached):', [s['name'] for s in missing])


def extras():
    """Launch post-hoc follow-ups that have no result yet, detached (a client disconnect cannot cancel them)."""
    collect()
    specs = read(LOCAL / 'specs.json')
    done = {p.stem for p in (LOCAL / 'training').glob('*.json')}
    known = {s['name'] for s in specs}
    wanted = extra_specs()
    new = [s for s in wanted if s['name'] not in known]
    missing = [s for s in wanted if s['name'] not in done]
    costs = read(LOCAL / 'costs.json')
    with modal.enable_output(), app.run(detach=True, environment_name=MODAL_ENVIRONMENT):
        put_state.remote({'specs.json': specs + new})
        calls = [train_bundle.spawn(b, dict(compile=costs['compile'])).object_id for b in bundles(missing, costs)]
        if not (LOCAL / 'zero_shot.json').exists():
            zero_shot.spawn()
    write(LOCAL / 'extras_calls.json', dict(calls=calls, names=[s['name'] for s in missing], at=time.time()))
    print(f'Launched {len(missing)} missing follow-up runs in {len(calls)} containers (detached).')


def rerun_ensembles():
    """Recompute every ensemble group from collected results (CPU only; logits already on the volume)."""
    results = {r['spec']['name']: r for r in (read(p) for p in (LOCAL / 'training').glob('*.json'))}
    specs = read(LOCAL / 'specs.json')
    groups = {k: v for k, v in ensemble_groups(results, specs).items() if v}
    with modal.enable_output(), app.run(environment_name=MODAL_ENVIRONMENT):
        calls = {k: ensemble.spawn(k, v) for k, v in groups.items()}
        for k, c in calls.items():
            value = c.get()
            print(k, [round(x, 5) for x in value['ensemble_validation_nll']])
    collect()


def resume_coordinator():
    prev = read(LOCAL / 'coordinator.json')
    try:
        modal.FunctionCall.from_id(prev['call_id']).cancel()
    except Exception:
        pass
    with modal.enable_output(), app.run(detach=True, environment_name=MODAL_ENVIRONMENT):
        call = coordinator.spawn()
    prev.update(call_id=call.object_id, resumed_at=time.time())
    write(LOCAL / 'coordinator.json', prev)
    print('Coordinator:', call.object_id)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('preflight', 'launch', 'collect', 'status', 'resume-coordinator', 'project', 'ensembles', 'extras', 'p1d'):
        parser.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    if args.preflight:
        run_preflight()
    elif args.launch:
        launch()
    elif args.collect:
        collect()
    elif args.status:
        status()
    elif args.resume_coordinator:
        resume_coordinator()
    elif args.p1d:
        p1d()
    elif args.extras:
        extras()
    elif args.ensembles:
        rerun_ensembles()
    elif args.project:
        projection(read(LOCAL / 'costs.json'))
    else:
        parser.print_help()
