"""Fixed, reproducible run matrix. Predictions are recorded before launch."""
from collections import Counter


def specs():
    out = []
    def add(problem, variant, lr=.003, seed=42, options=None, builder=None, prediction='', **extra):
        name = f'a5-study-{variant}-lr{lr:g}-s{seed}'
        out.append(dict(problem=problem, variant=variant, lr=lr, seed=seed,
                        run_name=name, options=options, builder=builder,
                        prediction=prediction, **extra))
    for method in ('softmax', 'mos', 'sigsoftmax', 'cplm'):
        for rank in (32,64,128,256,512):
            if method == 'softmax' and rank == 512: continue
            variant = method if rank == 512 else f'{method}-r{rank}'
            add(2, variant, prediction='Lower rank should hurt NLL; nonlinear/copy heads may rescue it, with added compute.', rank=rank, method=method)
    for v,w in ((256,64),(1024,64),(4096,64),(4096,128),(4096,256)):
        add(2,f'spam-v{v}-w{w}',.001,vocab=v,width=w,spam=True,
            prediction='Larger V slows copying at fixed width; extra width should improve learning, despite representability at low rank.')
    moe = {
        'random':dict(routing='random'), 'frozen':dict(routing='frozen'),
        'learned':{}, 'full':dict(top_k=4), 'unit':dict(unit=True),
        'frozen-unit':dict(routing='frozen',unit=True),
        'norm':dict(norm=True), 'cloned':dict(clone=True),
        **{f'balance-{b:g}':dict(balance=b) for b in (.001,.01,.1)},
        **{f'noise-{n:g}':dict(noise=n) for n in (.01,.05,.2)},
        'quantile':dict(quantile=True),
        'norm-balance':dict(norm=True,balance=.01),
        'norm-noise':dict(norm=True,noise=.05),
        'norm-cloned':dict(norm=True,clone=True),
        'norm-quantile':dict(norm=True,quantile=True),
        'balance-noise':dict(balance=.01,noise=.05),
        'balance-cloned':dict(balance=.01,clone=True),
        'norm-balance-noise':dict(norm=True,balance=.01,noise=.05),
        'norm-balance-cloned':dict(norm=True,balance=.01,clone=True),
    }
    for key,router in moe.items():
        add(3,'moe-'+key,options=dict(router=router),builder='experiments.a5_capacity.p3_moe:MoELM',
            prediction='Balance/norm may prevent routing collapse; balanced load alone need not improve NLL.')
    for key in ('learned','full','norm','norm-balance','quantile'):
        for lr in (.0015,.006):
            add(3,'moe-'+key,lr,options=dict(router=moe[key]),builder='experiments.a5_capacity.p3_moe:MoELM',prediction='LR can change the ordering; compare the same three-rate tuning budget.')
    for rate in (.25,.5):
        add(3,f'moe-quantile-rate{rate}',options=dict(router=dict(quantile=True),quantile_rate=rate),builder='experiments.a5_capacity.explorations:ScheduledMoE',prediction='Slower bias updates may reduce load oscillation.')
    for noise in (.05,.2):
        add(3,f'moe-anneal-{noise}',options=dict(router=dict(norm=True,balance=.01,noise=noise),decay_noise=True),builder='experiments.a5_capacity.explorations:ScheduledMoE',prediction='Early exploration followed by deterministic specialization may beat constant noise.')
    add(3,'moe-norm-balance-noise02',options=dict(router=dict(norm=True,balance=.01,noise=.2)),builder='experiments.a5_capacity.p3_moe:MoELM',prediction='Matched constant-noise control for annealed .2.')
    for key in ('learned','norm-balance'):
        add(3,'moe-'+key,seed=43,options=dict(router=moe[key]),builder='experiments.a5_capacity.p3_moe:MoELM',prediction='Check whether central effects exceed seed sensitivity.')
    for passes in (1,2,3,6):
        for lr in (.0015,.003,.006):
            if passes==1 and lr==.003:continue  # Supplied control.
            add(4,f'loop-r{passes}',lr,prediction='More sharing reduces storage but may hurt NLL at the same eight applications.')
    for norm,recall in ((True,0.),(False,.1),(False,.5),(False,1.),(True,.1),(True,.5),(True,1.)):
        add(4,f'loop-boundary-n{int(norm)}-a{recall}',options=dict(passes=6,boundary_norm=norm,recall=recall),builder='experiments.a5_capacity.p4_looping:LoopLM',prediction='Norm limits scale growth; recall refreshes input but can overwhelm refinement.')
    for norm,recall in ((True,0.),(True,.5)):
        for lr in (.0015,.006):
            add(4,f'loop-boundary-n{int(norm)}-a{recall}',lr,options=dict(passes=6,boundary_norm=norm,recall=recall),builder='experiments.a5_capacity.p4_looping:LoopLM',prediction='Tune the boundary interventions separately.')
    for passes in (3,9,12,18):
        for norm in (False,True):
            add(4,f'loop-deep-r{passes}-n{int(norm)}',options=dict(passes=passes,core_size=1,boundary_norm=norm),builder='experiments.a5_capacity.p4_looping:LoopLM',prediction='Extra loops add compute, not weights; improvement may saturate or reverse.')
    for passes in (6,18):
        for scale in (.25,.5):
            add(4,f'loop-scaled-r{passes}-s{scale}',options=dict(passes=passes,core_size=1,residual_scale=scale),builder='experiments.a5_capacity.explorations:ScaledLoop',prediction='Small learned shared updates may stabilize long iteration; they can also slow learning.')
    for name in ('loop-to-unique','unique-to-loop','loop-reset','unique-reset'):
        add(4,name,prediction='Untying preserves immediate function; averaging distinct layers may jump in loss. Adam reset controls isolate conversion.')
    for name in ('loop-r6','loop-to-unique'):
        add(4,name,seed=43,prediction='Repeat a central sharing comparison.')
    assert len({r['run_name'] for r in out})==len(out)
    return out


def counts():
    return dict(Counter('spam' if r.get('spam') else f"P{r['problem']}" for r in specs()))

if __name__=='__main__':
    import json
    print(json.dumps(dict(counts=counts(),runs=specs()),indent=2))
