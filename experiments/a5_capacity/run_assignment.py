"""Detached A5 jobs, durable results, and an automatically rebuilt PDF report.

python -m experiments.a5_capacity.run_assignment --launch
python -m experiments.a5_capacity.run_assignment --collect
"""
import argparse, io, json, math, os, time, traceback
from dataclasses import asdict, replace
from pathlib import Path
os.environ.setdefault('DL_ALCHEMY_MODAL_ENVIRONMENT','cs312-lizx')
import modal
from modal_utils import build_image, VOLUME_MOUNTS, user_volume, MODAL_ENVIRONMENT
from .assignment_plan import specs, counts

ROOT=Path(__file__).resolve().parent/'results'
REMOTE=Path('/root/data/a5-study-v1')
app=modal.App('a5-capacity-study',include_source=False)
image=build_image()


def write(path,value):
    def clean(v):
        if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [clean(x) for x in v]
        if isinstance(v,Path):return str(v)
        if isinstance(v,float) and not math.isfinite(v):return None
        return v
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n');tmp.replace(path)


def make_config(spec,smoke=False):
    from .sweeps import config
    if spec.get('spam'):
        from .p2_readout import training_config
        cfg=training_config(spec['vocab'],spec['width'],spec['lr'],root='/tmp/a5-spam')
    elif spec.get('builder'):
        cfg=config('dense',spec['lr'],model_builder=spec['builder'],model_builder_kwargs=spec['options'])
    else:cfg=config(spec['variant'],spec['lr'])
    cfg=replace(cfg,run_name=spec['run_name']+('-smoke' if smoke else ''),model_seed=spec['seed'],
                model_dir='/root/data/ckpts',wandb_online=False,metric_loggers=(),fail_on_nonfinite=True,
                latest_checkpoint_frequency=1000,num_evals=50)
    if smoke:
        kw=dict(cfg.model_builder_kwargs)
        if 'switch_step' in kw:kw['switch_step']=2
        cfg=replace(cfg,stop_at_step=3,num_evals=9375,model_builder_kwargs=kw)
    return cfg


@app.function(image=image,volumes=VOLUME_MOUNTS,cpu=2,timeout=1200)
def preflight():
    import torch,unittest
    from . import p1_depth_width as refs
    torch.set_num_threads(2)
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.discover('tests',pattern='test_a5_*.py'))
    release=refs.manifest()
    # The manifest already contains every final loss. Download only curves used
    # in the report, and omit high-dimensional training diagnostics.
    selected=[r for r in release['runs'] if (r['depth'],r['width']) in ((8,512),(62,192),(1,1280)) and r['lr']==.003]
    histories={}
    for r in selected:
        history=refs.load_history(r)
        keys={'optimizer_step','train_loss','val_loss','learning_rate','step'}
        if isinstance(history,list):
            history=[{k:v for k,v in x.items() if k in keys} for x in history]
        histories[r['cell_id']]=history
    return dict(passed=result.wasSuccessful(),tests=result.testsRun,log=stream.getvalue(),
                torch=torch.__version__,release=release,histories=histories)


def probes(model,cfg,spec):
    import torch
    from data import load_token_dataset
    from .diagnostics import measure_model,signal_profile
    from .p4_looping import LoopLM
    from train import evaluate
    from utils import create_batches
    validation=load_token_dataset(cfg.val_dataset,role='val',data_seed=cfg.data_seed)
    tokens=torch.as_tensor(validation[:8]['input_ids'].astype('int64'),device='cuda')
    # All head projections use exactly the same 8*127 held-out prediction positions.
    model=model.float().eval()
    torch.manual_seed(123)
    result=measure_model(model,tokens[:,:128])
    if not isinstance(model,LoopLM):
        result['signals']=signal_profile(model,tokens[:2,:128])
    if isinstance(model,LoopLM):
        result['loop_evaluations']=[]
        # Full native held-out set and context; do not compare these with 128-token probes.
        batches=create_batches(validation,4)
        for passes in (1,2,3,4,6,9,12,18):
            if not model.tied and passes>model.passes:continue
            model.eval_passes=passes
            value=float(evaluate(model,batches,cfg,'cuda'))
            from .accounting import costs
            kw={**cfg.model_builder_kwargs,'passes':passes,'core_size':model.core_size}
            compute=costs(replace(cfg,model_builder_kwargs=kw))['inference_flops_per_sequence']
            result['loop_evaluations'].append(dict(passes=passes,val_loss=value,inference_flops_per_sequence=compute))
        model.eval_passes=None
    return result


@app.function(image=image,volumes=VOLUME_MOUNTS,gpu='H100',cpu=8,memory=32768,
              max_containers=12,timeout=24*3600)
def train_one(spec,smoke=False):
    from .sweeps import train
    from .accounting import costs
    from train import training_run_name
    cfg=make_config(spec,smoke)
    dest=REMOTE/('smoke' if smoke else 'training')/(spec['run_name']+'.json')
    if dest.exists():return json.loads(dest.read_text())
    history_path=dest.with_suffix('.jsonl');history_path.parent.mkdir(parents=True,exist_ok=True)
    start=time.time();failure=None;status='complete';model=None
    with history_path.open('a',buffering=1) as log:
        def record(row):
            log.write(json.dumps(row)+'\n')
        try:model=train(cfg,metrics_callback=record)
        except Exception as exc:
            status='nonfinite' if 'non-finite' in str(exc).lower() or 'nonfinite' in str(exc).lower() else 'error'
            failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        finally:user_volume.commit()
    merged={}
    for line in history_path.read_text().splitlines():
        row=json.loads(line);merged[row['completed_steps']]=row
    history=[merged[k] for k in sorted(merged)]
    expected=3 if smoke else 800 if spec.get('spam') else 9375
    if status=='complete' and (not history or history[-1]['completed_steps']!=expected or 'val_loss' not in history[-1]):
        status='error';failure=dict(message='No final full-budget validation record.')
    result=dict(spec=spec,config=asdict(cfg),status=status,history=history,
                validation_loss=history[-1].get('val_loss') if status=='complete' else None,
                train_loss=history[-1].get('train_loss') if history else None,
                seconds=time.time()-start,failure=failure,checkpoint=str(Path(cfg.model_dir)/training_run_name(cfg)))
    if model is not None:result['costs']=costs(cfg,model)
    switch=Path(result['checkpoint'])/'switch_metrics.json'
    if switch.exists():result['switch']=json.loads(switch.read_text())
    # Persist training success independently of any diagnostic failure.
    write(dest,result);user_volume.commit()
    if status=='complete' and not smoke and not spec.get('spam'):
        try:result['probe']=probes(model,cfg,spec)
        except Exception:result['probe_error']=traceback.format_exc()
        write(dest,result);user_volume.commit()
    return result


@app.function(image=image,volumes=VOLUME_MOUNTS,gpu='H100',cpu=4,timeout=3600)
def reference_probe():
    from . import p1_depth_width as refs
    from .sweeps import config
    from .accounting import costs
    row=refs.best(8,512);model=refs.load_model(row)
    cfg=config('dense',row['lr'],wandb_online=False)
    result=dict(reference=row,probe=probes(model,cfg,{}),costs=costs(cfg,model))
    write(REMOTE/'reference_probe.json',result);user_volume.commit();return result


def refresh_report():
    from .report_assignment import build
    build(REMOTE)
    user_volume.commit()


@app.function(image=image,volumes=VOLUME_MOUNTS,cpu=2,memory=4096,timeout=24*3600)
def coordinator(jobs):
    """Survives the client disconnecting; no new training is launched here."""
    pending=list(jobs)
    while pending:
        remaining=[]
        for j in pending:
            try:value=modal.FunctionCall.from_id(j['call_id']).get(timeout=0)
            except TimeoutError:remaining.append(j);continue
            except Exception as exc:
                value=dict(status='infrastructure_error',spec=j.get('spec'),failure=dict(message=str(exc)))
            user_volume.reload()
            path=REMOTE/'reference_probe.json' if j['kind']=='reference' else REMOTE/'training'/(j['name']+'.json')
            write(path,value);user_volume.commit()
        pending=remaining
        user_volume.reload()
        write(REMOTE/'progress.json',dict(total=len(jobs),pending=len(pending),updated_at=time.time()))
        try:refresh_report()
        except Exception:write(REMOTE/'report_error.json',dict(traceback=traceback.format_exc()));user_volume.commit()
        if pending:time.sleep(45)
    return dict(root=str(REMOTE),report=str(REMOTE/'assignment5_report.pdf'))


@app.function(image=image,volumes=VOLUME_MOUNTS,cpu=1,timeout=600)
def snapshot():
    user_volume.reload()
    files={}
    for p in REMOTE.rglob('*'):
        if p.is_file() and p.suffix in ('.json','.csv','.pdf','.html','.png','.txt'):
            files[str(p.relative_to(REMOTE))]=p.read_bytes()
    return files


def collect():
    with modal.enable_output(),app.run(environment_name=MODAL_ENVIRONMENT):files=snapshot.remote()
    for name,data in files.items():
        p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    print('Collected',len(files),'artifacts into',ROOT,flush=True)


def resume_report():
    """Replace only the CPU collector, preserving all submitted training calls."""
    jobs=json.loads((ROOT/'jobs.json').read_text())
    previous=json.loads((ROOT/'coordinator.json').read_text())
    modal.FunctionCall.from_id(previous['call_id']).cancel()
    with modal.enable_output(),app.run(detach=True,environment_name=MODAL_ENVIRONMENT):
        call=coordinator.spawn(jobs)
        write(ROOT/'coordinator.json',dict(call_id=call.object_id,counts=counts(),environment=MODAL_ENVIRONMENT))
        print('Report coordinator:',call.object_id,flush=True)


def launch(preflight_only=False):
    ROOT.mkdir(parents=True,exist_ok=True)
    with modal.enable_output(),app.run(detach=True,environment_name=MODAL_ENVIRONMENT):
        checks=preflight.remote()
        write(ROOT/'preflight.json',{k:v for k,v in checks.items() if k not in ('release','histories')})
        write(ROOT/'release.json',checks['release']);write(ROOT/'public_histories.json',checks['histories'])
        print(checks['log'],flush=True)
        if not checks['passed']:raise RuntimeError('A5 preflight failed; no training submitted.')
        if preflight_only:return
        if (ROOT/'jobs.json').exists():raise RuntimeError('jobs.json already exists; use --collect. Avoid duplicate paid runs.')
        matrix=specs();write(ROOT/'plan.json',dict(counts=counts(),runs=matrix))
        smoke_names=['softmax-r32','mos','cplm-r32','moe-quantile','loop-to-unique','unique-to-loop','loop-scaled-r18-s0.5','moe-anneal-0.05']
        smoke_results=[]
        calls=[train_one.spawn(next(s for s in matrix if s['variant']==name),True) for name in smoke_names]
        for call in calls:
            result=call.get();smoke_results.append(result)
            write(ROOT/'smoke.json',smoke_results)
            if result['status']!='complete':raise RuntimeError(str(result['failure']))
        jobs=[]
        call=reference_probe.spawn();jobs.append(dict(kind='reference',name='reference',call_id=call.object_id))
        # Short copying tasks first, so useful results become available early.
        matrix=sorted(matrix,key=lambda s:not s.get('spam',False))
        for spec in matrix:
            call=train_one.spawn(spec)
            jobs.append(dict(kind='training',name=spec['run_name'],spec=spec,call_id=call.object_id))
            write(ROOT/'jobs.json',jobs)
        # Upload small provenance files with the mounted volume's batch API.
        with user_volume.batch_upload(force=True) as upload:
            for name in ('release.json','public_histories.json','plan.json','preflight.json','jobs.json','smoke.json'):
                upload.put_file(str(ROOT/name),str(REMOTE.relative_to('/root/data')/name))
        call=coordinator.spawn(jobs)
        write(ROOT/'coordinator.json',dict(call_id=call.object_id,counts=counts(),environment=MODAL_ENVIRONMENT))
        print('Coordinator:',call.object_id,'counts:',counts(),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');parser.add_argument('--preflight',action='store_true');parser.add_argument('--collect',action='store_true');parser.add_argument('--resume-report',action='store_true')
    args=parser.parse_args()
    if args.resume_report:resume_report()
    elif args.collect:collect()
    elif args.launch or args.preflight:launch(args.preflight)
    else:print(json.dumps(dict(counts=counts(),runs=specs()),indent=2))
