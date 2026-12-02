"""Matched-input A4 probes for released and newly trained checkpoints."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .diagnostics import profile, context_loss

PROFILE_ROWS = (0, 17, 53, 101)
CONTEXT_ROWS = 256


def inspect_model(model, tokens, with_context=False, context_tokens=None):
    streams = []
    handle = model.output_norm.register_forward_pre_hook(lambda m,a:streams.append(a[0].detach()))
    try:
        stats = profile(model, tokens)
    finally:
        handle.remove()
    h = streams[-1].float()
    stats['output_temporal_cosine'] = {
        str(lag): F.cosine_similarity(h[:,lag:], h[:,:-lag], dim=-1).mean().item()
        for lag in (1,4,16,64,256) if lag < h.shape[1]}
    stats['parameter_count'] = sum(p.numel() for p in model.parameters())
    if with_context:
        stats['context'] = {}
        for batch in context_tokens.split(16):
            full = context_loss(model,batch,1023)
            stats['context'].setdefault('full',[]).extend(full.tolist())
            for keep in (16,64,256,512):
                for first in (False,True):
                    delta=context_loss(model,batch,keep,first)-full
                    stats['context'].setdefault(f'{keep}_{int(first)}',[]).extend(delta.tolist())
    return stats


def measure_run(spec):
    from train import build_model
    from model_io import load_model
    from data import load_token_dataset,dclm_val_dataset
    from . import sweeps
    from .explorations import register
    register()
    data=load_token_dataset(dclm_val_dataset(),role='val',data_seed=42)
    tokens=torch.tensor(np.stack([data[i]['input_ids'] for i in PROFILE_ROWS]).astype('int64'),device='cuda')
    context=torch.tensor(data[:CONTEXT_ROWS]['input_ids'].astype('int64'),device='cuda')
    cfg=sweeps.config(spec['variant'],spec['lr'],wandb_online=False)
    root=Path(spec['root'])/spec['run_name']
    out=dict(spec=spec,profile_rows=PROFILE_ROWS,context_rows=CONTEXT_ROWS,stages={})
    for stage in ('init','early','final'):
        if stage=='init': model=build_model(cfg,'cuda')
        else:
            path=root if stage=='final' else (root/'early' if spec.get('public') else root/'step_100.pt')
            model=load_model(path,device='cuda',precision='fp32')
        out['stages'][stage]=inspect_model(model,tokens,stage=='final',context)
        del model
        torch.cuda.empty_cache()
    return out
