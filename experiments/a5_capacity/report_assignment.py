"""Build a <=20-page evidence report from durable, explicitly classified results."""
import csv, hashlib, html, json, math, os, textwrap
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
os.environ.setdefault('MPLCONFIGDIR','/tmp/a5-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def finite(x):return isinstance(x,(int,float)) and math.isfinite(x)


def fit_reference(points):
    """Bounded nonlinear least-squares search, in NLL space, using only numpy."""
    if len(points)<4:return None
    c=np.array([p['compute'] for p in points]);y=np.array([p['val_loss'] for p in points])
    c0=next(p['compute'] for p in points if p['depth']==8);x=c/c0
    low,high=0.,float(y.min()-.001);alo,ahi=.01,3.
    for _ in range(4):
        best=None
        for alpha in np.linspace(alo,ahi,151):
            z=x**(-alpha)
            linf=np.linspace(low,high,151)
            a=((y[None,:]-linf[:,None])*z).sum(1)/(z*z).sum()
            errors=((linf[:,None]+a[:,None]*z-y)**2).mean(1)
            j=int(errors.argmin())
            if a[j]>0 and (best is None or errors[j]<best[0]):best=(errors[j],float(linf[j]),float(a[j]),float(alpha))
        dl=(high-low)/50;da=(ahi-alo)/50
        _,l,a,alpha=best
        low,high=max(0.,l-dl),min(float(y.min()-.00001),l+dl)
        alo,ahi=max(.001,alpha-da),alpha+da
    return dict(L_inf=l,A=a,alpha=alpha,C0=c0,rmse=float(best[0]**.5),loss_min=float(y.min()),loss_max=float(y.max()),points=points)


def equivalent(fit,loss):
    if not fit or not finite(loss) or loss<=fit['L_inf']:return None
    return fit['C0']*(fit['A']/(loss-fit['L_inf']))**(1/fit['alpha'])


def build(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    plan=read(root/'plan.json',dict(runs=[],counts={}))
    release=read(root/'release.json',dict(runs=[],published_at='not fetched'))
    results=[read(p) for p in sorted((root/'training').glob('*.json'))] if (root/'training').exists() else []
    results=[r for r in results if r.get('spec')]
    complete=[r for r in results if r['status']=='complete' and finite(r.get('validation_loss'))]
    byname={r['spec']['run_name']:r for r in results}
    best={}
    for r in complete:
        name=r['spec']['variant']
        if name not in best or r['validation_loss']<best[name]['validation_loss']:best[name]=r
    refs=[r for r in release['runs'] if finite(r.get('val_loss')) and r.get('seed')==42 and r.get('tokens')==614400000]
    shapes={}
    from .p1_depth_width import architecture,training_flops
    for row in refs:
        key=(row['depth'],row['width'])
        if key not in shapes or row['val_loss']<shapes[key]['val_loss']:shapes[key]=dict(row,compute=training_flops(architecture(*key)))
    ladder=[shapes[d,64*d] for d in range(4,11) if (d,64*d) in shapes]
    fit=fit_reference(ladder)
    baseline=shapes.get((8,512))
    def interpolate(points,cost):
        points=sorted(points,key=lambda r:r['compute'])
        if len(points)<2 or not points[0]['compute']<=cost<=points[-1]['compute']:return None
        return float(np.interp(math.log(cost),[math.log(p['compute']) for p in points],[p['val_loss'] for p in points]))
    budget_answers=[];ratio_answers=[]
    if baseline:
        for mult in (1.25,1.5,2.,3.):
            c=mult*baseline['compute']
            deep=interpolate([r for (d,w),r in shapes.items() if w==512 and d>=8],c)
            wide=interpolate([r for (d,w),r in shapes.items() if d==8 and w>=512],c)
            if deep is not None and wide is not None:
                budget_answers.append(f'{mult:g}x d8 FLOPs: depth {deep:.4f}, width {wide:.4f} ({"depth" if deep<wide else "width"} lower)')
        for mult in (.25,.5,1.,2.,4.):
            choices=[]
            for ratio in (16,32,64,128,256):
                value=interpolate([r for (d,w),r in shapes.items() if w==ratio*d and 4<=d<=10],mult*baseline['compute'])
                if value is not None:choices.append((value,ratio))
            if choices:
                value,ratio=min(choices);ratio_answers.append(f'{mult:g}x: W/D={ratio}, NLL~{value:.4f} ({len(choices)} ratios overlap)')
    frontier=[]
    best_loss=float('inf')
    for row in sorted(shapes.values(),key=lambda r:r['compute']):
        if row['val_loss']<best_loss:
            frontier.append(row['cell_id']);best_loss=row['val_loss']
    write_shape=[]
    for (d,w),r in sorted(shapes.items()):
        write_shape.append(dict(depth=d,width=w,lr=r['lr'],val_loss=r['val_loss'],parameters=r['parameters'],training_flops=r['compute'],cell_id=r['cell_id'],trials=sum(x['depth']==d and x['width']==w for x in refs),frontier=r['cell_id'] in frontier))
    with (root/'depth_width.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['depth','width','lr','val_loss','parameters','training_flops','cell_id','trials','frontier']);writer.writeheader();writer.writerows(write_shape)
    refprobe=read(root/'reference_probe.json',{})
    now=datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M %Z')
    rows=[]
    for spec in plan['runs']:
        r=byname.get(spec['run_name'],{});cost=r.get('costs',{})
        ceq=equivalent(fit,r.get('validation_loss'))
        rows.append(dict(variant=spec['variant'],problem=spec['problem'],lr=spec['lr'],seed=spec['seed'],
                         status=r.get('status','pending'),train_loss=r.get('train_loss'),val_loss=r.get('validation_loss'),
                         parameters=cost.get('parameters'),training_flops=cost.get('training_flops'),
                         inference_flops_per_sequence=cost.get('inference_flops_per_sequence'),
                         efficiency=ceq/cost['training_flops'] if ceq and cost.get('training_flops') else None,
                         extrapolated=not(fit['loss_min']<=r['validation_loss']<=fit['loss_max']) if fit and finite(r.get('validation_loss')) else None,
                         checkpoint=r.get('checkpoint'),run_name=spec['run_name'],probe_error=r.get('probe_error'),failure=r.get('failure')))
    if rows:
        with (root/'outcomes.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    counts={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})}
    write=lambda name,value:(root/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    write('summary.json',dict(updated_at=now,status_counts=counts,planned=plan['counts'],reference_fit=fit,
                             public_shapes=len(shapes),published_at=release['published_at'],
                             probe_failures=[r['spec']['run_name'] for r in complete if r.get('probe_error')]))
    pages=[];images=[];page_number=0
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    pdf=PdfPages(root/'assignment5_report.pdf')
    def page(title,paragraphs=(),draw=None):
        nonlocal page_number
        page_number+=1
        fig=plt.figure(figsize=(8.5,11));fig.text(.07,.95,title,fontsize=17,weight='bold',color='#153f52')
        y=.905
        for para in paragraphs:
            lines=textwrap.wrap(para,103,break_long_words=False,replace_whitespace=False) or ['']
            fig.text(.07,y,'\n'.join(lines),va='top',fontsize=9.3,linespacing=1.45)
            y-=.019*len(lines)+.015
        if draw:draw(fig,y)
        fig.text(.07,.035,f'CS312 A5 | {now} | completed {len(complete)}/{len(plan["runs"])}',fontsize=8,color='#666666')
        fig.text(.93,.035,str(page_number),ha='right',fontsize=8)
        pdf.savefig(fig)
        image=f'page-{page_number:02}.png';fig.savefig(root/image,dpi=110);images.append(image)
        plt.close(fig);pages.append((title,list(paragraphs)))
    def missing(ax,message='Awaiting completed runs'):
        ax.text(.5,.5,message,ha='center',va='center',transform=ax.transAxes);ax.set_axis_off()
    def nll(name):return f"{best[name]['validation_loss']:.5f}" if name in best else 'pending'
    def compare(a,b):
        if a not in best or b not in best:return f'{a} versus {b}: pending.'
        x,y=best[a],best[b]
        return f"{a}: {x['validation_loss']:.5f} (LR {x['spec']['lr']:g}); {b}: {y['validation_loss']:.5f} (LR {y['spec']['lr']:g}); loss difference first-minus-second {x['validation_loss']-y['validation_loss']:+.5f}."
    def table(fig,headers,data,top=.78,bottom=.12,font=8):
        ax=fig.add_axes([.055,bottom,.89,max(.10,top-bottom)]);ax.axis('off')
        if not data:missing(ax);return
        tab=ax.table(cellText=data,colLabels=headers,cellLoc='left',loc='upper left',bbox=[0,0,1,1])
        tab.auto_set_font_size(False);tab.set_fontsize(font)
        for (r,c),cell in tab.get_celld().items():
            cell.set_edgecolor('#dddddd')
            if r==0:cell.set_facecolor('#dfeaf0');cell.set_text_props(weight='bold')
    page('Capacity: experiments and prediction evidence',[
        f"Report snapshot: {now}. Status: {counts}. This report updates from completed artifacts. Pending cells are not empirical conclusions. The complete CSV contains every configuration, failure, compute estimate and checkpoint path.",
        'Plan: 19 readout runs, five 800-update SpamLang runs, 40 MoE runs and 40 looping runs. Reuse released dense/depth-width models. The 99 full runs use 600,000 sequences, context 1024, batch 64, four microbatches, 9,375 AdamW updates, linear decay, 1% warmup, weight decay .1, clipping 1, QK norm, seed 42 unless labeled 43. Validation uses the native held-out split. No test-set selection is performed.',
        'Order: correctness checks and GPU smoke runs; released reference analysis; short copying tasks; readout/routing/sharing comparisons; checkpoint diagnostics; report synthesis. No architecture is declared better solely because it has lower loss: stored weights, training compute and inference compute are separate.',
        f"Source snapshot: {release['published_at']}; {len(refs)} finite seed-42 full-budget supplied trials and {len(shapes)} distinct shapes. release.json preserves cell IDs, public URLs, learning rates and checkpoint checksums. Public source: https://wandb.ai/hashimoto-group/public-alchemy-a5 . Unequal LR-search budgets make close differences provisional.",
        'FLOPs: multiply-add = 2; training = 3 times forward matmuls; include Q/K/V/O projections, SwiGLU, readout and full T-by-T attention products. Count executed layers and selected experts, not all stored weights. Include MoS projections/gate and CPLM pointer projections/products. Omit elementwise operations, optimizer, sorting/padding and evaluation. Inference means one 1024-token prefill, not cached single-token decoding. Tokens count input slots (1024 per sequence); loss scores 1023 next tokens.',
        'Sources for reasoning: a5_capacity.pdf pp. 1–9; lecture_09.pdf, especially pp. 7, 15, 26–31, 35–41 and 43–50. The supplied A4 quiz is used for question style, not treated as an A5 answer key. This report does not submit anything to Gradescope.'
    ])
    def p1_plot(fig,y):
        ax=fig.add_axes([.11,.19,.81,.57])
        for ratio in (16,32,64,128,256):
            pts=[shapes[d,ratio*d] for d in range(4,11) if (d,ratio*d) in shapes]
            trials=[r for r in refs if r['width']==ratio*r['depth'] and 4<=r['depth']<=10]
            if not pts:continue
            line=ax.plot([r['compute'] for r in pts],[r['val_loss'] for r in pts],'o-',label=f'W/D={ratio}')[0]
            ax.scatter([training_flops(architecture(r['depth'],r['width'])) for r in trials],[r['val_loss'] for r in trials],s=9,alpha=.18,color=line.get_color())
        ax.set(xscale='log',xlabel='Estimated training FLOPs',ylabel='Validation NLL (nats/token)');ax.legend();ax.grid(alpha=.2)
    page('P1: depth and width at fixed data budget',[
        'Each solid point is the best available LR at a shape, including trials without retained weights. Faint dots show LR trials. Search budgets differ. Compare at overlapping compute budgets; the best raw loss across the plot usually belongs to a more expensive model.',
        'Prediction: moderate changes in shape should matter less than total useful capacity, but one-layer extremes can lose compositional power. Theoretical depth separations concern constructed functions, not a guarantee about trained language-model loss.'
    ],p1_plot)
    extremes=[]
    for d,w in ((8,512),(62,192),(1,1280)):
        matching=[r for r in refs if r['depth']==d and r['width']==w and abs(r['lr']-.003)<1e-9]
        if matching:
            r=min(matching,key=lambda r:r['val_loss']);extremes.append((d,w,r))
    extra=[]
    for (d,w),r in sorted(shapes.items()):
        if (d==8 and w>=512) or (w==512 and d>=8):
            extra.append([f'{d} x {w}',f"{r['val_loss']:.5f}",f"{r['compute']/1e15:.1f}",f"{r['lr']:g}",str(sum(x['depth']==d and x['width']==w for x in refs))])
    winner=min(extremes,key=lambda x:x[2]['val_loss']) if extremes else None
    p1text=[
        'P1(a)(i): Interpolating NLL linearly in log(FLOPs) along fixed-width and fixed-depth supplied curves: '+('; '.join(budget_answers) if budget_answers else 'pending')+'. These are interpolated comparisons, not newly trained points.',
        'P1(a)(ii): Neither infinite-width nor infinite-depth universality is a universal practical winner. The theorem supplies weights that exist, not a feasible learning algorithm. Depth can represent oscillatory/compositional functions efficiently, but fragile constructions and sequential cost can offset that advantage (lecture pp. 10–18, 26–31).',
        'P1(a)(iii): Best interpolated ratio within observed overlapping ranges: '+('; '.join(ratio_answers) if ratio_answers else 'pending')+'. depth_width.csv records every selected trial, tuning count and empirical frontier flag. Choices with only one overlapping ratio are not comparative evidence.',
        ('P1(b): Same-LR (.003) results: '+ '; '.join(f'{d}x{w}: {r["val_loss"]:.5f}' for d,w,r in extremes)+f'. Lowest loss: {winner[0]}x{winner[1]}. Parameter matching does not ensure FLOP matching.') if winner else 'P1(b): awaiting supplied same-LR extremes.'
    ]
    page('P1 answers: finite-budget shape decisions',p1text,lambda f,y:table(f,['Depth x width','Best NLL','PFLOPs','LR','Trials'],extra,top=min(y-.02,.53),font=8))
    def ref_plot(fig,y):
        ax=fig.add_axes([.12,.14,.78,.48])
        if not fit:missing(ax);return
        xx=np.geomspace(min(p['compute'] for p in ladder),max(p['compute'] for p in ladder),200)
        ax.plot(xx,fit['L_inf']+fit['A']*(xx/fit['C0'])**(-fit['alpha']),label='Bounded least-squares fit')
        ax.scatter([p['compute'] for p in ladder],[p['val_loss'] for p in ladder])
        for p in ladder:ax.annotate(f"d{p['depth']}",(p['compute'],p['val_loss']))
        ax.set(xscale='log',xlabel='Training FLOPs',ylabel='Validation NLL');ax.legend();ax.grid(alpha=.2)
    page('Dense-equivalent compute and efficiency',[
        'Fit L(C)=L_inf + A(C/C0)^(-alpha), C0=d8 cost. Invert to Ceq(L)=C0[A/(L-L_inf)]^(1/alpha). Efficiency epsilon=Ceq(L)/C_actual; a higher value means a better loss for this analytic compute yardstick. It is not a hardware speedup.',
        (f"Fit: L_inf={fit['L_inf']:.5f}, A={fit['A']:.5f}, alpha={fit['alpha']:.5f}; NLL RMSE={fit['rmse']:.5f}. Interpolation domain is [{fit['loss_min']:.5f}, {fit['loss_max']:.5f}]." if fit else 'Reference fit pending.'),
        'The seven d4–d10 points keep the token budget fixed and have unequal LR search coverage. The fit is descriptive and can be ill-conditioned; extrapolated efficiencies are explicitly flagged in outcomes.csv. They are not compute-optimal scaling-law estimates. Stored expert weights must not be inserted wholesale into a dense 6NT calculation.'
    ],ref_plot)
    def ranks(fig,y):
        axes=[fig.add_axes([.12,.48,.8,.27]),fig.add_axes([.12,.13,.8,.25])]
        basepts={r:best[f'softmax-r{r}']['validation_loss'] for r in (32,64,128,256) if f'softmax-r{r}' in best}
        if baseline:basepts[512]=baseline['val_loss']
        for method in ('softmax','mos','sigsoftmax','cplm'):
            pts=[]
            for rank in (32,64,128,256,512):
                name=method if rank==512 else f'{method}-r{rank}'
                loss=basepts.get(rank) if method=='softmax' else best[name]['validation_loss'] if name in best else None
                if loss is not None:pts.append((rank,loss))
            if pts:
                axes[0].plot(*zip(*pts),'o-',label=method)
                delta=[(r,basepts[r]-l) for r,l in pts if r in basepts]
                if delta:axes[1].plot(*zip(*delta),'o-',label=method)
        for ax in axes:ax.set(xscale='log',xlabel='Vocabulary-head rank');ax.grid(alpha=.2)
        axes[0].set_ylabel('Validation NLL');axes[1].set_ylabel('Ordinary NLL - method NLL');axes[0].legend()
    page('P2: rank and readout interventions',[
        'The full ordinary reference is supplied d8. Each intervention constrains the vocabulary branch only; the CPLM pointer always reads the full width-512 state. MoS uses four components. Positive improvement means lower loss than ordinary softmax at the same rank. Full-width MoS uses four factorized width-512 components, as in the release.',
        'Prediction: severe rank restriction should hurt learning. MoS and Sigsoftmax change output geometry; CPLM also adds a causal copying gradient path. Small NLL gains must be weighed against output/pointer compute.'
    ],ranks)
    def gradient_spam(fig,y):
        ax=fig.add_axes([.12,.54,.8,.23]);pts=[]
        for rank in (32,64,128,256):
            r=best.get(f'softmax-r{rank}',{});g=r.get('probe',{}).get('gradient_energy')
            if g:pts.append((rank,g['suppressed_fraction'],g['random_subspace_reference']))
        g=refprobe.get('probe',{}).get('gradient_energy')
        if g:pts.append((512,g['suppressed_fraction'],g['random_subspace_reference']))
        if pts:
            ax.plot([p[0] for p in pts],[p[1] for p in pts],'o-',label='Measured outside energy');ax.plot([p[0] for p in pts],[p[2] for p in pts],'--',label='Random-subspace reference');ax.set(xscale='log',xlabel='Head rank',ylabel='Energy fraction');ax.legend(fontsize=7)
        else:missing(ax,'Head-gradient diagnostics pending')
        ax=fig.add_axes([.12,.13,.8,.29])
        for r in complete:
            if r['spec'].get('spam'):
                s=r['spec'];h=r['history'];line=ax.plot([x['completed_steps'] for x in h],[x['val_loss'] for x in h],label=f"V{s['vocab']}, W{s['width']}")[0]
                ax.axhline(math.log(s['vocab']),color=line.get_color(),linestyle=':',alpha=.3)
        ax.set(xlabel='Optimizer updates',ylabel='SpamLang validation NLL');ax.legend(fontsize=7);ax.grid(alpha=.2)
    page('P2: backward bottleneck and copying',[
        'Projection diagnostics use the first eight native validation sequences truncated to 128 tokens: 1,016 matched targets, FP32 SVD, ratio of summed squared energies. A large excluded fraction is expected even for an independent rank-512 subspace (87.5%). It is a local head-space measurement, not a claim that those gradients can never be learned.',
        'SpamLang has 102,400 independent training symbol draws, not 6.55M independent symbols. Expected draws per identity: 400 for V=256, 100 for V=1024, 25 for V=4096. Dotted lines are log(V). The rule is representable with low dimension; slow learning alone does not prove insufficient expressivity.'
    ],gradient_spam)
    ranktext=[]
    base_rank=[(r,best[f'softmax-r{r}']['validation_loss']) for r in (32,64,128,256) if f'softmax-r{r}' in best]
    if baseline:base_rank.append((512,baseline['val_loss']))
    effective=[]
    for method in ('mos','sigsoftmax','cplm'):
        for rank in (32,64,128,256,512):
            name=method if rank==512 else f'{method}-r{rank}'
            if name not in best:continue
            loss=best[name]['validation_loss'];matches=[]
            for (r0,l0),(r1,l1) in zip(base_rank,base_rank[1:]):
                if min(l0,l1)<=loss<=max(l0,l1) and l0!=l1:
                    matches.append(math.exp(math.log(r0)+(loss-l0)/(l1-l0)*math.log(r1/r0)))
            label=f'{matches[0]:.1f}' if len(matches)==1 else 'outside/ambiguous'
            effective.append([method,str(rank),f'{loss:.5f}',label])
    ranktext=[
        'P2 answers: The previous plots report loss, gain at matched rank and outside-gradient energy. This table estimates loss-equivalent ordinary rank by interpolation in log(rank), only across observed adjacent ordinary ranks. It is not the mathematical rank of the intervention. Nonmonotonic or out-of-range matches are labeled ambiguous/outside.',
        compare('softmax-r32','softmax-r256'),
        'Synthesis: output rank limits distributions across contexts, not the number of distinct labels a classifier can identify. MoS mixes probabilities, not logits. Sigsoftmax applies a nonlinear logit transform. CPLM cannot copy a token absent from the causal prefix, and its sink returns mass to the vocabulary branch. Look for larger rescue at low rank and diminishing gains as the ordinary head improves. Empirical significance needs more seeds than most of these comparisons have.'
    ]
    page('P2 answers: loss-equivalent rank',ranktext,lambda f,y:table(f,['Method','Rank','NLL','Equivalent rank'],effective,top=min(y-.02,.6),font=8))
    def moe_loss(fig,y):
        data=[]
        for name,r in sorted(best.items()):
            if r['spec']['problem']==3:
                cost=r.get('costs',{});ceq=equivalent(fit,r['validation_loss']);eff=ceq/cost['training_flops'] if ceq and cost else None
                data.append([name.replace('moe-',''),f"{r['spec']['lr']:g}",f"{r['validation_loss']:.4f}",f"{cost.get('parameters',0)/1e6:.1f}",f"{eff:.2f}" if eff else '-'])
        table(fig,['Router','Best LR','NLL','M weights','Efficiency*'],data,top=min(y-.02,.78),font=7)
    page('P3: routing outcomes and resource cost',[
        'Top-1 has four stored experts and one selected expert per token. Full mixture evaluates all four and must pay their matmul cost. Random routing uses unit weights; frozen-unit and learned-unit are matched weighting controls. Hard argmax with unit weights and no auxiliary objective gives the router no ordinary task gradient.',
        '*Efficiency is against the d4–d10 fit. Check outcomes.csv extrapolated flags. Best-of-three LRs for learned/full/norm/norm-balance/quantile are not equally tuned with the single-LR exploratory combinations.'
    ],moe_loss)
    def router_plot(fig,y):
        names=['moe-random','moe-frozen','moe-learned','moe-unit','moe-balanced','moe-balance-0.01','moe-norm','moe-quantile','moe-norm-balance']
        fields=['load_cv','entropy','mean_max_probability']
        for j,field in enumerate(fields):
            ax=fig.add_axes([.12,.14+j*.19,.8,.15])
            for name in names:
                r=best.get(name,{});stats=r.get('probe',{}).get('router_layers',[])
                if stats and stats[0].get(field) is not None:ax.plot(range(1,len(stats)+1),[s[field] for s in stats],'.-',label=name.replace('moe-',''))
            ax.set(ylabel=field,xlabel='Layer' if j==0 else '');ax.grid(alpha=.2)
            if j==2:ax.legend(fontsize=6,ncol=3)
    page('P3 diagnostics: load, entropy and confidence',[
        'CV=std(load)/mean(load); normalized entropy is 1 for uniform probabilities; mean maximum probability is .25 for uniform scores. Statistics are per layer on matched held-out positions, with noise disabled. Quantile assignment uses biased scores, but entropy/confidence use unbiased probabilities. Random selection has load statistics only.',
        'Balanced loads do not establish useful specialization. High probability entropy can coexist with collapsed argmax choices: small score differences may select the same expert for many tokens. Read all three measurements alongside NLL.'
    ],router_plot)
    page('P3 answers and original-router predictions',[
        compare('moe-learned','moe-random'),compare('moe-learned','moe-frozen'),compare('moe-full','moe-learned'),
        compare('moe-norm-balance','moe-learned'),compare('moe-anneal-0.05','moe-norm-balance-noise'),compare('moe-anneal-0.2','moe-norm-balance-noise02'),
        'Original design: linearly anneal Gaussian logit noise to zero over 9,375 updates, keeping RMS-normalized routing and balance=.01 fixed. Compare .05 and .2 initial noise with their constant-noise controls. Hypothesis: early exploration avoids premature assignments while late deterministic routing enables specialization. A negative result would suggest the fixed partition or continuous regularization mattered more.',
        'Quantile sensitivity: use the released update at rate 1 and interpolate the new bias with the previous bias at rates .25 and .5. The update aggregates all four microbatches and applies only after an optimizer step. This changes lag, not the unbiased combine probabilities.',
        'Synthesis: random/frozen routing test whether extra conditional weights help without an adaptive router. Learned routing can fail through collapse or poor gradient signals. Balance, normalization, noise and cloned initialization address different mechanisms, so combinations require their own measurements. Training loss for balanced models includes auxiliary loss; use held-out NLL for cross-method comparisons.'
    ])
    def loop_capacity(fig,y):
        data=[]
        if baseline:data.append(['dense supplied',f"{baseline['lr']:g}",f"{baseline['val_loss']:.5f}",f"{baseline['parameters']/1e6:.2f}",'8'])
        for name in ('loop-r1','loop-r2','loop-r3','loop-r6','loop-boundary-n1-a0.0','loop-boundary-n0-a0.5','loop-boundary-n1-a0.5'):
            if name in best:
                r=best[name];c=r['costs'];data.append([name.replace('loop-',''),f"{r['spec']['lr']:g}",f"{r['validation_loss']:.5f}",f"{c['parameters']/1e6:.2f}",str(c['executed_depth'])])
        table(fig,['Architecture','Best LR','NLL','M parameters','Applications'],data,top=min(y-.02,.65),bottom=.3,font=8)
    page('P4: sharing at eight applications',[
        'R=1,2,3,6 use 6,3,2,1 unique core blocks, plus separate prelude and coda. All execute eight blocks. Unique totals are 8,5,4,3. Each sharing pattern has LR .0015/.003/.006; supplied dense .003 replaces that duplicate run. Fixed-application sharing saves parameter and optimizer-state storage, not forward matmuls.',
        compare('loop-r6','loop-r2'),
        'Boundary maps are applied after every core pass including the last, before coda. Four controls: identity; non-affine RMSNorm; h+alpha*prelude; RMSNorm(h)+alpha*prelude. Alpha=.1,.5,1 explores scale. Prelude/coda remain distinct. Larger alpha is not automatically stronger useful memory: it can overwhelm evolving features.'
    ],loop_capacity)
    def signal_plot(fig,y):
        series={name:r.get('probe',{}).get('signals',[]) for name,r in best.items() if name in ('loop-r6','loop-boundary-n1-a0.0','loop-boundary-n0-a0.5','loop-boundary-n1-a0.5')}
        series['dense']=refprobe.get('probe',{}).get('signals',[])
        for j,field in enumerate(('activation_rms','gradient_rms','relative_update')):
            ax=fig.add_axes([.12,.14+j*.2,.8,.16])
            for name,ss in series.items():
                if ss:ax.plot([s['application'] for s in ss],[s[field] for s in ss],'.-',label=name)
            ax.set(yscale='log',ylabel=field,xlabel='Prelude, core applications, coda' if j==0 else '')
            if j==2:ax.legend(fontsize=6)
            ax.grid(alpha=.2)
    page('P4: repeated computation and signal propagation',[
        'FP32 state-gradient probes use next-token loss at all scored positions, not last-token-only loss. For single-block cores each hook measures an application; prelude/coda appear separately. Relative update is ||output-input||RMS/||input||RMS. The probe itself excludes the following boundary map from the block update measurement.',
        'Growing activations, disappearing state gradients, or shrinking relative updates suggest different failure modes. Small relative updates can mean refinement or ineffective computation; large updates can mean useful transformations or instability. Loss determines which interpretation is plausible.'
    ],signal_plot)
    def loop_eval(fig,y):
        ax=fig.add_axes([.12,.16,.8,.57]);drawn=0
        for name in ('loop-r2','loop-r3','loop-r6','loop-boundary-n1-a0.0','loop-boundary-n1-a0.5','loop-deep-r18-n1'):
            r=best.get(name,{});ev=r.get('probe',{}).get('loop_evaluations',[])
            if not ev:continue
            line=ax.plot([p['inference_flops_per_sequence'] for p in ev],[p['val_loss'] for p in ev],'o-',label=name)[0];drawn+=1
            trained=r['config']['model_builder_kwargs']['passes']
            for p in ev:
                if p['passes']==trained:ax.scatter(p['inference_flops_per_sequence'],p['val_loss'],s=110,facecolors='none',edgecolors=line.get_color())
        if not drawn:missing(ax)
        else:ax.set(xlabel='Inference FLOPs per 1024-token prefill',ylabel='Native validation NLL');ax.legend(fontsize=7);ax.grid(alpha=.2)
    page('P4(c): more inference loops are not free',[
        'Each checkpoint is evaluated with core passes 1,2,3,4,6,9,12,18 where feasible, on the full native validation split. These are checkpoint evaluations, not additional training runs. A ring marks the trained loop count. Multi-block cores execute core_size * passes, so equal pass counts need not imply equal FLOPs.',
        'Prediction: extra inference loops may initially help and then hurt. Reusing weights does not imply a convergent iterative algorithm. A model trained at one count can specialize its states to that trajectory. The loss-minimizing count must be measured, and the best loss may not give the best loss/compute tradeoff.'
    ],loop_eval)
    def deep_switch(fig,y):
        ax=fig.add_axes([.12,.43,.8,.30])
        for norm in (0,1):
            pts=[]
            for passes in (3,6,9,12,18):
                name=('loop-r6' if not norm else 'loop-boundary-n1-a0.0') if passes==6 else f'loop-deep-r{passes}-n{norm}'
                if name in best:pts.append((passes,best[name]['validation_loss']))
            if pts:
                ax.plot(*zip(*pts),'o-',label=f'Norm={norm}; actual training')
                early=[p for p in pts if p[0]<=12]
                if len(early)>=3:
                    a,b=np.polyfit([1/p[0] for p in early],[p[1] for p in early],1)
                    ax.scatter(18,a/18+b,marker='x',s=80,label=f'Norm={norm}; 1/R extrapolation')
        ax.set(xlabel='Training core passes (total depth R+2)',ylabel='Validation NLL');ax.legend(fontsize=7);ax.grid(alpha=.2)
        data=[]
        for name in ('loop-to-unique','unique-to-loop','loop-reset','unique-reset'):
            if name not in best:continue
            r=best[name];events={e['phase']:e['loss'] for e in r.get('switch',[])}
            data.append([name,f"{events.get('before',float('nan')):.4f}",f"{events.get('after',float('nan')):.4f}",f"{r['validation_loss']:.4f}"])
        table(fig,['Switch at 4,688','Before','After','Final NLL'],data,top=.33,bottom=.14,font=8)
    page('P4(d–e): depth extrapolation and switching',[
        'Three unique blocks train at 3,6,9,12,18 core passes; norm and identity boundaries are compared. The exploratory L=a/R+b fit uses only counts <=12 and predicts 18; the actual 18-loop run checks the extrapolation. This model is descriptive, not a law. Fixed tokens mean different training compute.',
        'At step 4,688: untying clones shared weights; tying averages six independent blocks. Both reset Adam and preserve LR/data progress. Reset-only controls isolate optimizer disruption. Learned shared residual scale (.25 or .5 initialization) is an additional design at 6 and 18 loops.'
    ],deep_switch)
    eval_answers=[]
    for name,r in best.items():
        ev=r.get('probe',{}).get('loop_evaluations',[])
        if ev and name in ('loop-r6','loop-boundary-n1-a0.0','loop-boundary-n1-a0.5'):
            win=min(ev,key=lambda e:e['val_loss']);eval_answers.append(f"{name}: best tested passes={win['passes']}, NLL={win['val_loss']:.5f}.")
    page('Prediction answers and quiz reasoning',[
        'Q: Does more stored capacity mean more inference compute? Answer: not necessarily. Four-expert top-1 MoE stores four MLPs but selects one; full mixture evaluates four. Looping goes the other direction: fewer unique weights, repeated computation. Always name the constrained resource.',
        'Q: Can a rank-32 head predict 4,096 labels? Answer: yes. Rank limits families of logits/log probabilities across contexts, not the number of distinct argmax labels. The ordinary log-probability matrix has rank at most r+1. SpamLang separates representability from how quickly training finds the rule.',
        'Q: Which gradient survives a linear head? Answer: hidden gradient is W^T(p-one_hot(y)); error orthogonal to col(W) vanishes on that backward pass. The head can rotate during training. Compare measured excluded energy with 1-r/4096, not with zero.',
        'Q: Does balanced routing prove specialization? Answer: no. CV measures loads, entropy measures probability sharpness, and max probability measures confidence. None establishes semantic specialization. Learned-unit hard routing has no task gradient through argmax.',
        'Q: Should test-time depth always help? Answer: no; count changes the distribution of recurrent states. '+(' '.join(eval_answers) if eval_answers else 'Measured best loop counts are pending.'),
        'Q: Which sharing conversion preserves the immediate function? Answer: shared-to-unique cloning, up to numerical noise. Averaging independent layers generally does not. Compare the immediate loss jump and subsequent recovery with Adam-reset controls.',
        'Quiz method from the sample: state the metric and sign of the gap; cite a concrete matched comparison; give a mechanism; qualify LR/seed uncertainty. A theoretical expressivity theorem cannot by itself determine a numerical loss-regret interval.',
        'Further action: inspect failed runs before retrying; prioritize any missing required controls; add LR trials only where divergence or an endpoint optimum affects the conclusion; repeat small central gains. The current fixed budget is 104 jobs; no automatic unbounded tuning is authorized by this plan.'
    ])
    def learning_curves(fig,y):
        groups=[('Readout',('softmax-r32','softmax-r256','mos-r32','sigsoftmax-r32','cplm-r32')),
                ('MoE',('moe-random','moe-frozen','moe-learned','moe-full','moe-norm-balance')),
                ('Sharing',('loop-r2','loop-r6','loop-to-unique','unique-to-loop','loop-reset','unique-reset'))]
        for j,(title,names) in enumerate(groups):
            ax=fig.add_axes([.12,.13+(2-j)*.205,.8,.16])
            for name in names:
                r=best.get(name)
                if not r:continue
                h=r['history'];line=ax.plot([p['completed_steps'] for p in h],[p['val_loss'] for p in h],label=name)[0]
                ax.plot([p['completed_steps'] for p in h],[p['train_loss'] for p in h],color=line.get_color(),linestyle=':',alpha=.5)
            ax.set(ylabel=title+' NLL',xlabel='Optimizer updates' if j==2 else '')
            ax.grid(alpha=.2)
            if ax.lines:ax.legend(fontsize=5.5,ncol=2)
    page('Training trajectories and held-out outcomes',[
        'Solid: native validation loss. Dotted: the current training minibatch objective at each evaluation. Balanced MoE training includes its auxiliary loss. The curves distinguish slower learning from an observed final gap, but this fixed token budget cannot establish an irreducible asymptote. Each plotted variant uses its lowest completed validation-loss run; see the registry for LR and seed.',
        'The automatic report includes all completed runs and separately lists failures. Empty curves remain pending. Per-evaluation JSON records are the source of truth; no missing losses are interpolated along training time.'
    ],learning_curves)
    # Three compact registry pages keep the entire report to 19 pages.
    for start in range(0,len(rows),35):
        subset=rows[start:start+35]
        data=[]
        for r in subset:
            loss=f"{r['val_loss']:.4f}" if finite(r['val_loss']) else '-'
            trainloss=f"{r['train_loss']:.4f}" if finite(r['train_loss']) else '-'
            data.append([r['variant'],f"{r['lr']:g}/{r['seed']}",r['status'],trainloss,loss])
        page(f'Run registry {start+1}–{min(start+35,len(rows))}',[
            'Full training histories, model/optimizer checkpoints, diagnostics, exact options and compute estimates are retained in JSON/CSV. Training loss is the last training minibatch objective, not an epoch average; balanced MoE includes its auxiliary term. All displayed validation losses are native held-out NLL.'
        ],lambda f,y,data=data:table(f,['Variant','LR / seed','Status','Train','Val NLL'],data,top=.81,bottom=.12,font=6.7))
    pdf.close()
    assert page_number<=20,page_number
    body=''.join(f'<section><h2>{html.escape(title)}</h2>'+''.join(f'<p>{html.escape(p)}</p>' for p in paragraphs)+f'<img src="{img}" loading="lazy"></section>' for (title,paragraphs),img in zip(pages,images))
    (root/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>A5 Capacity report</title><style>body{font:16px/1.5 system-ui;max-width:950px;margin:30px auto}img{width:100%}section{margin:40px 0}</style><h1>Assignment 5: Capacity</h1><p><a href="assignment5_report.pdf">PDF report</a> · <a href="outcomes.csv">All outcomes</a></p>'+body)
    (root/'report.txt').write_text('\n\n'.join(title+'\n'+'\n\n'.join(paras) for title,paras in pages))
    write('sources.json',{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*.json') if p.name!='sources.json'})
    print(f'Report: {root}/assignment5_report.pdf ({page_number} pages)',flush=True)

if __name__=='__main__':
    import sys
    build(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results')
