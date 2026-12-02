"""Durable A4 training, public-data analysis and checkpoint-probe orchestration.

--launch submits initial jobs; --watch collects and submits selected probes and
bounded LR extensions. --status only collects. A result never means 'complete'
unless training reaches the full 9,375-update budget or records nonfinite failure.
"""
import argparse,asyncio,json,math,os,time
from dataclasses import asdict,replace
from pathlib import Path
import modal
from modal_utils import build_image,VOLUME_MOUNTS,user_volume,MODAL_ENVIRONMENT,secrets

ROOT=Path(__file__).resolve().parent/'results'
REMOTE=Path('/root/data/a4-experiments-v1')
# build_image already mounts the source with results/checkpoints excluded.
# Modal's automatic package mount would also upload live report artifacts.
app=modal.App('a4-complete-assignment',include_source=False)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def clean(v):
        if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [clean(x) for x in v]
        if isinstance(v,float) and not math.isfinite(v):return None
        return v
    tmp=path.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(clean(value),indent=2)+'\n');tmp.replace(path)


def make_config(spec):
    from .explorations import register
    from .sweeps import config
    register()
    return config(spec['variant'],spec['lr'],run_name=spec['run_name'],wandb_online=False,
                  fail_on_nonfinite=True,model_dir='/root/data/ckpts',latest_checkpoint_frequency=1000,
                  num_micro_batches=spec.get('num_micro_batches',1))


@app.function(image=build_image(),volumes=VOLUME_MOUNTS,cpu=2,timeout=1200)
def preflight():
    import unittest,io,torch
    torch.set_num_threads(1)
    stream=io.StringIO();suite=unittest.defaultTestLoader.discover('tests',pattern='test_a4_*.py')
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    manifest=json.loads(Path('/root/shared_data/a4_stability/manifest.json').read_text())
    return dict(passed=result.wasSuccessful(),tests=result.testsRun,log=stream.getvalue(),
                torch=torch.__version__,manifest=manifest)


@app.function(image=build_image(),volumes=VOLUME_MOUNTS,gpu=os.environ.get('A4_TRAIN_GPU','H100'),max_containers=4,timeout=12*3600)
def train_one(spec,smoke=False):
    import traceback
    from train import train
    cfg=make_config(spec)
    if smoke:cfg=replace(cfg,run_name=cfg.run_name+'-smoke',stop_at_step=3,keep_checkpoint_steps=(),num_evals=1)
    dest=REMOTE/'training'/f'{cfg.run_name}.json'
    if dest.exists():
        cached=json.loads(dest.read_text())
        if cached['status']!='error' or not spec.get('retry_error'):return cached
        write(REMOTE/'attempts'/f"{cfg.run_name}-failed-{int(time.time())}.json",cached)
    dest.parent.mkdir(parents=True,exist_ok=True)
    history_path=dest.with_suffix('.jsonl');start=time.time();failure=None;status='complete'
    with history_path.open('a',buffering=1) as log:
        try:
            train(cfg,metrics_callback=lambda row:log.write(json.dumps(row)+'\n'))
        except Exception as exc:
            failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
            status='nonfinite' if ('non-finite' in str(exc).lower() or 'nonfinite' in str(exc).lower()) else 'error'
        finally:user_volume.commit()
    merged={}
    for line in history_path.read_text().splitlines():
        row=json.loads(line);merged.setdefault(row['completed_steps'],{}).update(row)
    rows=[merged[k] for k in sorted(merged)]
    if status=='complete' and (not rows or rows[-1]['completed_steps']!=(3 if smoke else 9375) or 'val_loss' not in rows[-1]):
        status='error';failure={'message':'Missing final training/validation record'}
    result=dict(spec=spec,config=asdict(replace(cfg,metric_loggers=())),status=status,history=rows,
                validation_loss=rows[-1].get('val_loss') if rows and status=='complete' else None,
                seconds=time.time()-start,failure=failure)
    write(dest,result);user_volume.commit();return result


@app.function(image=build_image(),volumes=VOLUME_MOUNTS,gpu='H100',max_containers=2,timeout=3*3600)
def probe_one(spec):
    from .probes import measure_run
    dest=REMOTE/'probes'/f"{spec['run_name']}.json"
    if dest.exists():return json.loads(dest.read_text())
    result=measure_run(spec);write(dest,result);user_volume.commit();return result


@app.function(image=build_image(),volumes=VOLUME_MOUNTS,secrets=secrets(include_wandb=True),cpu=1,timeout=1800)
def public_histories():
    import wandb
    manifest=json.loads(Path('/root/shared_data/a4_stability/manifest.json').read_text())
    api=wandb.Api(timeout=90);out=[]
    for run in api.runs('hashimoto-group/public-alchemy-a4',filters={'tags':{'$in':['a4-release-v1']}}):
        # Small history fields only; full public RMS histories remain linked at source.
        hist=list(run.scan_history(keys=['optimizer_step','val_loss'],page_size=1000))
        out.append(dict(name=run.name,url=run.url,summary=dict(run.summary),history=hist))
    return dict(runs=out,expected=manifest['expected'])


def initial_specs():
    from .explorations import register
    from .sweeps import VARIANTS
    register();out=[]
    for name,v in VARIANTS.items():
        if v.problem not in (3,4):continue
        for factor in (.5,1.,2.):
            lr=float(f'{v.center*factor:.8g}')
            out.append(dict(problem=v.problem,variant=name,lr=lr,run_name=f'a4-own-{name}-lr{lr:g}'))
    # Check a genuine low-boundary trend; no-residual's flat collapsed losses
    # are investigated once below range too, rather than called an optimum.
    for name,lr in [('d8-gated-norm',.001125),('d8-no-residual',.000375)]:
        out.append(dict(problem=1,variant=name,lr=lr,run_name=f'a4-own-{name}-lr{lr:g}',extension=True))
    return out


def manifest():return json.loads((ROOT/'jobs.json').read_text()) if (ROOT/'jobs.json').exists() else []


def launch():
    jobs=manifest();seen={j['name'] for j in jobs}
    with modal.enable_output(),app.run(detach=True,environment_name=MODAL_ENVIRONMENT):
        if not (ROOT/'tests.json').exists():
            checks=preflight.remote();write(ROOT/'tests.json',checks);write(ROOT/'public_manifest.json',checks['manifest'])
            print(checks['log'],flush=True)
            if not checks['passed']:raise RuntimeError('Preflight failed')
        elif not json.loads((ROOT/'tests.json').read_text())['passed']:raise RuntimeError('Preflight failed')
        if not (ROOT/'smoke.json').exists():
            smokes=[]
            for name in ['d8-adaptivehalf','gru-normalized-minimal','gru']:
                spec=dict(variant=name,lr=.003,run_name='a4-gpucheck-'+name,problem=4 if name.startswith('gru') else 3)
                result=train_one.remote(spec,smoke=True);smokes.append(result)
                if result['status']!='complete':
                    write(ROOT/'smoke_failure.json',result);raise RuntimeError(str(result['failure']))
            write(ROOT/'smoke.json',smokes)
        if 'public_histories' not in seen:
            call=public_histories.spawn();jobs.append(dict(kind='public',name='public_histories',call_id=call.object_id))
            write(ROOT/'jobs.json',jobs)
        for spec in initial_specs():
            if spec['run_name'] in seen:continue
            call=train_one.spawn(spec)
            jobs.append(dict(kind='training',name=spec['run_name'],spec=spec,call_id=call.object_id))
            write(ROOT/'jobs.json',jobs);print('Launched',spec['run_name'],flush=True)
        public=json.loads((ROOT/'public_manifest.json').read_text())['runs']
        for variant in sorted({r['variant'] for r in public}):
            best=min((r for r in public if r['variant']==variant and r['status']=='complete'),key=lambda r:r['validation_loss'])
            spec=dict(variant=variant,lr=best['lr'],run_name=best['run_name'],public=True,
                      root='/root/shared_data/a4_stability',problem=best['problem'])
            name='probe-'+spec['run_name']
            if name in seen:continue
            call=probe_one.spawn(spec)
            jobs.append(dict(kind='probe',name=name,spec=spec,call_id=call.object_id));write(ROOT/'jobs.json',jobs)
    return jobs


def result_path(j):
    return ROOT/('probes' if j['kind']=='probe' else 'training' if j['kind']=='training' else 'public')/(j['name']+'.json')


def collect(jobs):
    async def one(j):
        p=result_path(j)
        if p.exists():return True
        try:value=await modal.FunctionCall.from_id(j['call_id']).get.aio(timeout=0)
        except TimeoutError:return False
        except Exception as exc:
            write(ROOT/'collection_errors'/(j['name']+'.json'),dict(error=str(exc),job=j));return False
        write(p,value);(ROOT/'collection_errors'/(j['name']+'.json')).unlink(missing_ok=True)
        print('Collected',j['name'],flush=True);return True
    async def all_jobs():return await asyncio.gather(*(one(j) for j in jobs))
    return asyncio.run(all_jobs())


def followups(jobs):
    """One LR extension per boundary, then probe each architecture's best run."""
    pending=[];seen={j['name'] for j in jobs}
    variants=sorted({j['spec']['variant'] for j in jobs if j['kind']=='training'})
    for variant in variants:
        group=[j for j in jobs if j['kind']=='training' and j['spec']['variant']==variant]
        if not all(result_path(j).exists() for j in group):continue
        runs=[json.loads(result_path(j).read_text()) for j in group]
        if any(r['status']=='error' for r in runs):continue
        finite=[r for r in runs if r['status']=='complete' and r['validation_loss'] is not None]
        if not finite:continue
        best=min(finite,key=lambda r:r['validation_loss']);spec=best['spec']
        rates=sorted(r['spec']['lr'] for r in runs)
        # At most one geometric extension on each side; keep the full budget.
        if spec['problem'] in (3,4):
            side='low' if spec['lr']==rates[0] else 'high' if spec['lr']==rates[-1] else None
            if side and not any(r['spec'].get('extension_side')==side for r in runs):
                lr=spec['lr']*(.5 if side=='low' else 2)
                extra=dict(spec,lr=lr,run_name=f'a4-own-{variant}-lr{lr:g}',extension_side=side)
                if extra['run_name'] not in seen:pending.append(('training',extra));continue
        name='probe-'+spec['run_name']
        if name not in seen:pending.append(('probe',dict(spec,public=False,root='/root/data/ckpts')))
    if pending:
        with modal.enable_output(),app.run(detach=True,environment_name=MODAL_ENVIRONMENT):
            for kind,spec in pending:
                name=('probe-' if kind=='probe' else '')+spec['run_name']
                call=(probe_one if kind=='probe' else train_one).spawn(spec)
                jobs.append(dict(kind=kind,name=name,spec=spec,call_id=call.object_id));write(ROOT/'jobs.json',jobs)
                print('Follow-up',name,flush=True)
    return jobs


def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--watch',action='store_true');p.add_argument('--status',action='store_true')
    args=p.parse_args();ROOT.mkdir(parents=True,exist_ok=True)
    jobs=launch() if args.launch else manifest();previous=-1
    while True:
        states=collect(jobs)
        if args.watch:
            try:
                jobs=followups(jobs)
                (ROOT/'submission_error.txt').unlink(missing_ok=True)
            except Exception:
                import traceback
                (ROOT/'submission_error.txt').write_text(traceback.format_exc())
                # Keep collecting already-running jobs after a transient build or
                # submission failure. Each successful spawn was saved atomically.
                jobs=manifest()
                print('Follow-up submission failed; retrying next poll.',flush=True)
        print(f'{sum(states)}/{len(jobs)} calls collected',flush=True)
        if sum(states)!=previous:
            try:
                import importlib,traceback
                from . import report_assignment,report_text
                importlib.reload(report_text)
                importlib.reload(report_assignment).build()
                (ROOT/'report_error.txt').unlink(missing_ok=True)
            except Exception:
                (ROOT/'report_error.txt').write_text(traceback.format_exc())
                print('Report build failed; collection continues. See report_error.txt.',flush=True)
            previous=sum(states)
        if not args.watch:break
        if all(states) and len(states)==len(jobs) and not (ROOT/'submission_error.txt').exists():
            from .audit_assignment import write_audit
            result=write_audit()
            if not result['complete']:
                raise RuntimeError('Collected jobs did not pass completion audit; see results/completion.json')
            print('All experiments, diagnostics, and the report passed completion audit.',flush=True)
            break
        time.sleep(45)

if __name__=='__main__':main()
