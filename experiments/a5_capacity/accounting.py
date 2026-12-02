"""Analytic matmul FLOPs. FLOPs are algorithmic, not measured hardware work."""
def costs(cfg, model=None):
    c=cfg.model_config
    d,w,i,v,t=c.num_hidden_layers,c.hidden_size,c.intermediate_size,c.vocab_size,c.context_length
    kw=cfg.model_builder_kwargs
    applications=(2+kw.get('core_size',(d-2)//kw.get('passes',1))*kw['passes']) if 'passes' in kw else d
    router=kw.get('router')
    k=router.get('top_k',1) if router is not None else 1
    # Forward matmuls per input position, including dense attention score/value products.
    block=applications*(2*(4*w*w+3*k*w*i)+4*t*w)
    routing=applications*2*w*4 if router is not None else 0
    method=kw.get('method','softmax');rank=kw.get('rank')
    if method=='mos':
        r=rank or w;head=4*2*(w*r+r*v)+2*w*4
    elif rank is not None:head=2*(w*rank+rank*v)
    else:head=2*w*v
    if cfg.model_builder and cfg.model_builder.endswith(':CPLM'):
        # q/k projections, qk products, sink and copy gate. Scatter/normalization omitted.
        head+=4*w*w+2*t*w+4*w
    forward=block+routing+head
    tokens=cfg.num_train_sequences*t
    return dict(parameters=sum(p.numel() for p in model.parameters()) if model is not None else None,
                training_flops=3*forward*tokens,
                inference_flops_per_sequence=forward*t,
                executed_depth=applications,tokens=tokens,
                convention='2 FLOPs per multiply-add; train=3x forward; full-context prefill; attention uses full T*T; excludes elementwise, optimizer, routing sort/padding, and evaluation.')
