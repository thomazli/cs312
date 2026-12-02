"""Problem 4 measurements with matched-size random blocks and full validation."""
from contextlib import nullcontext
import json
import numpy as np
import torch
from experiments.a3_optimization import hessian as hs
from experiments.a3_optimization import hessian_checkpoints as cp
from experiments.a3_optimization.hessian_measure import measure,scaled,continue_projected


def random_energy(H, blocks, probes=4, seed=912):
    """Uniform random partition with exactly the same block cardinalities."""
    keys=list(blocks);counts=[hs.block_size(blocks[k]) for k in keys]
    generator=torch.Generator(device=H.device).manual_seed(seed)
    permutation=torch.randperm(H.size,generator=generator,device=H.device)
    bounds=np.cumsum([0]+counts)
    groups=[permutation[int(a):int(b)] for a,b in zip(bounds[:-1],bounds[1:])]
    energy=np.zeros((probes,len(keys),len(keys)))
    for j,indices in enumerate(groups):
        for k in range(probes):
            z=torch.zeros(H.size,device=H.device)
            z[indices]=hs.random_signs(len(indices),generator,H.device)
            hz=H.hvp(z)
            for i,target in enumerate(groups):
                energy[k,i,j]=float(hz[target].square().sum(dtype=torch.float64))
    return dict(blocks=keys,sizes=counts,per_probe=energy.tolist(),seed=seed)


def full_validation(model,config):
    from train import load_train_and_val_datasets,evaluate
    from utils import create_batches
    _,val=load_train_and_val_datasets(config)
    # FP32 weights and the same mixed-precision validation protocol as training.
    return float(evaluate(model,create_batches(val['val'],64),config,'cuda'))


def execute(job,folder):
    if 'continue' in job:
        path=folder/f"{job['name']}.history.partial.jsonl"
        path.unlink(missing_ok=True)
        records=continue_projected(**job['continue'],log=path)
        return dict(spec=job,records=records)
    options=dict(job['measure'])
    run=options.pop('run');step=options.pop('step',9375)
    factors=options.pop('scale',{})
    want_validation=options.pop('full_validation',False)
    want_random=options.pop('random_energy',False)
    model,_,config=cp.load(run,step,'cuda')
    extra={}
    if want_validation:
        extra['validation_before']=full_validation(model,config)
        probe=cp.probe('cuda')
        # All-vocabulary prediction comparison, in bounded chunks, in FP32.
        maximum=0.;sum_squared=0.;count=0
        with torch.no_grad():
            for batch in probe.split(4):
                baseline=model(input_ids=batch)
                with scaled(model,factors):changed=model(input_ids=batch)
                delta=(changed-baseline).float()
                maximum=max(maximum,float(delta.abs().max()))
                sum_squared+=float(delta.square().sum(dtype=torch.float64));count+=delta.numel()
        extra.update(max_logit_change=maximum,rms_logit_change=(sum_squared/count)**.5)
    with scaled(model,factors):
        if want_validation:extra['validation_loss']=full_validation(model,config)
        result=measure(model,**options)
        if want_random:
            with hs.ProbeHessian(model,cp.probe('cuda')) as H:
                result['random_energy']={}
                for label,labeler in [('family',hs.family_of),('layer',hs.layer_of)]:
                    blocks=hs.partition(H.names,H.sizes,labeler)
                    result['random_energy'][label]=random_energy(H,blocks)
    return dict(run=run,step=step,tokens=step*cp.TOKENS_PER_STEP,
                scale=factors,spec=job,**result,**extra)
