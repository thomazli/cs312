"""Durable, file-logged runs for Problems 3 and 4; collect/report as calls finish."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import time

import modal
from modal_utils import MODAL_ENVIRONMENT, MODAL_MODEL_DIR, VOLUME_MOUNTS, build_image, user_volume
from train import TrainConfig, training_run_name

ROOT = Path(__file__).resolve().parent / 'results'
REMOTE = Path('/root/data/a3-p34')
app = modal.App('a3-problems-3-4')


def training_runs():
    runs = {'p3': {}, 'p4': {}}
    for label, schedule in [('full_base', 'constant'), ('full_half', 'step750x0.5'), ('full_double', 'step750x2')]:
        runs['p3'][label] = dict(kind='full',changes=dict(learning_rate=.01,lr_schedule=schedule))
    runs['p3']['mini_base'] = dict(kind='mini',changes={})
    sweeps = {'learning_rate': (.001, .006, .01), 'batch_size': (16,128,256),
              'beta1': (0., .5, .99), 'beta2': (.9,.99,.999),
              'weight_decay': (0.,.01,1.), 'embedding_init_scale': (.25,4.,16.)}
    for key, values in sweeps.items():
        for value in values:
            changes = {key:value}
            runs['p3'][f'mini_{key}_{value:g}'] = dict(kind='mini',changes=changes)
    for gain in (.25,1.,4.,16.):
        runs['p4'][f'coordinate_gain_{gain:g}'] = dict(kind='coordinate',head_gain=gain)
    return runs


def config_for(problem,label,spec):
    if spec['kind']=='coordinate':
        config=TrainConfig(model_builder='experiments.a3_optimization.coordinate_model:CoordinateLM',
                          model_builder_kwargs={'head_gain':spec['head_gain']},metric_loggers=())
    else:
        from experiments.a3_optimization.p3_edge_of_stability import full_batch,minibatch
        config=(full_batch(32,1500,**spec['changes']) if spec['kind']=='full'
                else minibatch(**spec['changes']))
    return replace(config,wandb_online=False,run_name_suffix=f'{problem}-files-v1-{label}')


def hessian_jobs():
    from experiments.a3_optimization.p4_inside_the_hessian import LOOK_JOBS, SUBSPACE_JOBS
    jobs = []
    for source in LOOK_JOBS:
        job = {'name':source['name'], 'measure':dict(source['measure'])}
        job['measure'].update(hutchinson_probes=8, random_energy=True)
        jobs.append(job)
    tensors = ['model.norm.weight', 'lm_head.weight']
    for gain in (1.,.25,4.,16.):
        jobs.append(dict(name=f'b-rescale-{gain:g}', measure=dict(run='adamw',step=9375,
            extremes=True, families=True, tensors=tensors, full_validation=True,
            scale={'model.norm.weight':gain,'lm_head.weight':1/gain})))
    jobs.extend(SUBSPACE_JOBS)
    for arm in ('full','top','removed'):
        jobs.append(dict(name=f'c-{arm}-k20-refresh50',
            **{'continue':dict(run='sgdm',step=1526,k=20,steps=300,refresh=50,
                              reset_momentum=True,transform=arm)}))
    return jobs


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, gpu='H100',
              max_containers=1, timeout=8*60*60)
def run_training(problem, label, spec):
    from train import train
    folder=REMOTE/problem/label; folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'result.json'
    if dest.exists(): return json.loads(dest.read_text())
    config=replace(config_for(problem,label,spec),model_dir=str(MODAL_MODEL_DIR))
    with (folder/'history.jsonl').open('a',buffering=1) as log:
        try:
            train(config,metrics_callback=lambda row:log.write(json.dumps(row)+'\n'))
        finally:
            user_volume.commit()
    history={}
    for line in (folder/'history.jsonl').read_text().splitlines():
        row=json.loads(line);history.setdefault(row['completed_steps'],{}).update(row)
    rows=[history[s] for s in sorted(history)]
    if not rows or 'val_loss' not in rows[-1]: raise RuntimeError('Missing final metrics')
    metadata=asdict(replace(config,metric_loggers=()))
    result=dict(label=label,problem=problem,config=metadata,run_name=training_run_name(config),history=rows)
    tmp=dest.with_suffix('.partial');tmp.write_text(json.dumps(result));tmp.replace(dest)
    user_volume.commit()
    return result


@app.function(image=build_image(),volumes=VOLUME_MOUNTS,gpu='H100',
              max_containers=1,timeout=8*60*60)
def run_hessian(job):
    from experiments.a3_optimization.extended_hessian import execute
    folder=REMOTE/'p4';folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f"{job['name']}.json"
    if dest.exists(): return json.loads(dest.read_text())
    try:
        result=execute(job,folder)
        result.update(label=job['name'],problem='p4')
        tmp=dest.with_suffix('.partial');tmp.write_text(json.dumps(result));tmp.replace(dest)
        return result
    finally:
        user_volume.commit()


@app.function(image=build_image(),volumes=VOLUME_MOUNTS,cpu=2,timeout=1200)
def preflight():
    import io,unittest,torch
    from experiments.a3_optimization.hessian_checkpoints import SHIPPED,SHIPPED_ROOT,STEPS
    missing=[]
    for name in SHIPPED.values():
        for filename in ['metadata.json']+[f'step_{s}.pt' for s in STEPS if s]:
            if not (SHIPPED_ROOT/name/filename).exists():missing.append(str(SHIPPED_ROOT/name/filename))
    if missing:raise FileNotFoundError('\n'.join(missing))
    torch.set_num_threads(1)
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover('tests',pattern='test_a3_*.py')
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    return dict(passed=result.wasSuccessful(),tests=result.testsRun,skipped=len(result.skipped),
                log=stream.getvalue(),checkpoints_verified=True,torch=torch.__version__)


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def launch():
    runs=training_runs()
    for problem in ('p3','p4'):(ROOT/problem).mkdir(parents=True,exist_ok=True)
    manifest=ROOT/'p34_jobs.json'
    jobs=json.loads(manifest.read_text()) if manifest.exists() else []
    submitted={(j['problem'],j['label']) for j in jobs}
    with modal.enable_output(),app.run(detach=True,environment_name=MODAL_ENVIRONMENT):
        tests=preflight.remote()
        for problem in ('p3','p4'):write_json(ROOT/problem/'tests.json',tests)
        print(tests['log'],flush=True)
        if not tests['passed']:raise RuntimeError('Preflight tests failed')
        for problem,configs in runs.items():
            for label,config in configs.items():
                if (problem,label) in submitted:continue
                call=run_training.spawn(problem,label,config)
                jobs.append(dict(problem=problem,label=label,kind='train',call_id=call.object_id))
                write_json(manifest,jobs);print(f'Launched {problem}/{label}: {call.object_id}',flush=True)
        for job in hessian_jobs():
            label=job['name']
            if ('p4',label) in submitted:continue
            call=run_hessian.spawn(job)
            jobs.append(dict(problem='p4',label=label,kind='hessian',call_id=call.object_id))
            write_json(manifest,jobs);print(f'Launched p4/{label}: {call.object_id}',flush=True)
    return jobs


def collect_ready(jobs):
    import asyncio
    async def one(job):
        path=ROOT/job['problem']/f"{job['label']}.json"
        if path.exists():return True
        try:result=await modal.FunctionCall.from_id(job['call_id']).get.aio(timeout=0)
        except TimeoutError:return False
        except Exception as exc:
            write_json(ROOT/job['problem']/f"{job['label']}.error.json",dict(error=str(exc),job=job))
            print(f"Could not collect {job['problem']}/{job['label']}: {exc}",flush=True)
            return False
        write_json(path,result)
        (ROOT/job['problem']/f"{job['label']}.error.json").unlink(missing_ok=True)
        print(f"Collected {job['problem']}/{job['label']}",flush=True)
        return True
    async def all_jobs():return await asyncio.gather(*(one(j) for j in jobs))
    return asyncio.run(all_jobs())


def launch_final_measurements(jobs):
    submitted={j['label'] for j in jobs if j['problem']=='p4'}
    pending=[]
    for label,spec in training_runs()['p4'].items():
        config=config_for('p4',label,spec)
        dest=ROOT/'p4'/f'{label}.json'; name=f'b-trained-{label}'
        if dest.exists() and name not in submitted:
            pending.append(dict(name=name,measure=dict(run=training_run_name(config),step=9375,
                extremes=True,families=True,tensors=['lm_head.weight'],full_validation=True)))
    if pending:
        with modal.enable_output(),app.run(detach=True,environment_name=MODAL_ENVIRONMENT):
            for job in pending:
                call=run_hessian.spawn(job)
                jobs.append(dict(problem='p4',label=job['name'],kind='hessian',call_id=call.object_id))
                write_json(ROOT/'p34_jobs.json',jobs)
    return jobs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status',action='store_true')
    parser.add_argument('--launch-only',action='store_true')
    parser.add_argument('--watch',action='store_true',help='Resume collection of submitted calls')
    args=parser.parse_args()
    jobs=json.loads((ROOT/'p34_jobs.json').read_text()) if args.status or args.watch else launch()
    if args.launch_only:return
    previous=None
    while True:
        states=collect_ready(jobs)
        if not args.status:jobs=launch_final_measurements(jobs)
        complete=sum(states)
        print(f'{complete}/{len(jobs)} submitted calls complete.',flush=True)
        signature=(complete,len(list(ROOT.glob('p[34]/*.error.json'))))
        if signature!=previous:
            import importlib
            from experiments.a3_optimization import plot_p34
            importlib.reload(plot_p34).analyze(ROOT)
            previous=signature
        if args.status or (len(jobs)==53 and complete==len(jobs)):break
        time.sleep(45)


if __name__=='__main__':main()
