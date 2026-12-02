"""Reports that distinguish measured findings from theoretical working models."""
import argparse,csv,html,json,os,math
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/a3-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME','/tmp/a3-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PREFIX='logging/sharpness/'


def save(fig,folder,name):
    for ext in ('png','pdf'):fig.savefig(folder/f'{name}.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)


def load(folder):
    out={}
    for p in folder.glob('*.json'):
        r=json.loads(p.read_text())
        if isinstance(r,dict) and r.get('label') and not p.name.endswith('.error.json'):out[r['label']]=r
    return out


def write_report(folder,title,count,expected,findings,models,images,rows):
    folder.mkdir(parents=True,exist_ok=True)
    for error_path in folder.glob('*.error.json'):
        error=json.loads(error_path.read_text())
        findings.append(f"Collection/execution error for {error_path.name}: {error.get('error','unknown error')}. "
                        'This result is not counted as a completed experiment.')
    summary=dict(completed=count,expected=expected,findings=findings,working_models=models,runs=rows)
    def finite(value):
        if isinstance(value,dict):return {k:finite(v) for k,v in value.items()}
        if isinstance(value,list):return [finite(v) for v in value]
        if isinstance(value,float) and not math.isfinite(value):return None
        return value
    summary=finite(summary)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    if rows:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (folder/'results.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    notes=''.join(f'<li>{html.escape(s)}</li>' for s in findings) or '<li>No completed measurements yet.</li>'
    mental=''.join(f'<li>{html.escape(s)}</li>' for s in models)
    table=''.join('<tr>'+''.join(f'<td>{html.escape(str(r.get(k,"")))}</td>' for k in keys)+'</tr>' for r in rows) if rows else ''
    document=('<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<title>{title}</title><style>body{{font:16px/1.6 system-ui;max-width:1350px;margin:32px auto;padding:0 24px;color:#182638}}'
        'img{width:100%}table{border-collapse:collapse;font-size:12px}td,th{padding:6px 10px;border-bottom:1px solid #ddd}'
        '.table{overflow:auto}.pending{background:#fff2c7;padding:12px}</style>'
        f'<h1>{title}</h1><p>{count}/{expected} calls complete.</p>'
        + ('<p class="pending">Preliminary: experiments are still running. The working models below are theory and interpretation; '
           'only the measured-findings section reports completed experiments.</p>' if count<expected else '')
        + '<h2>Measured findings</h2><ul>'+notes+'</ul><h2>Usable intuitions and working models</h2><ul>'+mental+'</ul>'
        + ''.join(f'<img src="{name}.png" alt="{name.replace("_"," ")}">' for name in images)
        + '<p>One model/data seed per setting; time samples and Hutchinson probes are not independent training replicates. '
        'Eigenpair residuals are diagnostics of numerical convergence, not statistical confidence intervals. '
        'A small residual does not by itself prove that no larger eigenvalue was missed.</p>'
        '<p><a href="summary.json">Summary JSON</a> · <a href="tests.json">Numerical checks</a>'
        + (' · <a href="results.csv">Result CSV</a>' if rows else '')+'</p>'
        + ('<p>Background: <a href="https://arxiv.org/abs/2103.00065">Cohen et al., Edge of Stability</a>.</p>' if 'Problem 3' in title else
           '<p>Background: <a href="https://arxiv.org/abs/1703.04933">Dinh et al., Sharp Minima Can Generalize</a>; '
           '<a href="https://arxiv.org/abs/1812.04754">Gur-Ari et al., Gradient Descent Happens in a Tiny Subspace</a>. '
           'These are background hypotheses and cautions, not substitutes for the measurements above.</p>')
        + ('<div class="table"><table><tr>'+''.join(f'<th>{html.escape(k)}</th>' for k in keys)+'</tr>'+table+'</table></div>' if rows else '')
        + '</html>')
    (folder/'report.html').write_text(document)


def p3(folder):
    runs=load(folder);rows=[];findings=[];images=[]
    for label,run in runs.items():
        bad=[h['completed_steps'] for h in run['history'] if not np.isfinite(h['train_loss'])]
        if bad:findings.append(f'{label}: training loss becomes nonfinite at update {min(bad)}; treat this as a divergent setting.')
    full=[r for k,r in runs.items() if k.startswith('full_')]
    if full:
        fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
        for index,r in enumerate(full):
            color=plt.get_cmap('tab10')(index)
            measured=[h for h in r['history'] if PREFIX+'lambda_max' in h]
            steps=np.array([h['optimizer_step'] for h in measured]);lam=np.array([h[PREFIX+'lambda_max'] for h in measured])
            lr=np.array([h['learning_rate_applied'] for h in measured]);loss=[h['train_loss'] for h in measured]
            axes[0].plot(steps,lam,label=r['label'],color=color);axes[0].plot(steps,2/lr,'--',alpha=.5,color=color)
            axes[1].plot(loss,lam,label=r['label'],color=color);axes[2].plot(steps,lr*lam/2,label=r['label'],color=color)
            resid=[h[PREFIX+'residual'] for h in measured]
            late=[h[PREFIX+'eta_lambda']/2 for h in measured if h['optimizer_step']>=1000 and h[PREFIX+'residual']<=.1]
            row=dict(label=r['label'],kind='full_batch',final_loss=r['history'][-1].get('val_loss'),
                     median_late_stability_ratio=float(np.median(late)) if late else None,
                     max_solver_residual=max(resid,default=None))
            rows.append(row)
            if late:findings.append(f"{r['label']}: median ηλ/2 after update 1,000 is {np.median(late):.3f} "
                                   '(using measurements with residual ≤0.1).')
            early=[h[PREFIX+'lambda_max'] for h in measured if 500<=h['optimizer_step']<750]
            later=[h[PREFIX+'lambda_max'] for h in measured if h['optimizer_step']>=1000]
            if early and later:findings.append(f"{r['label']}: median λ before the LR change (updates 500–749) "
                f"is {np.median(early):.1f}; after update 1,000 it is {np.median(later):.1f}.")
        axes[0].set(xlabel='Update before measurement',ylabel='λmax',yscale='log',title='Sharpness; dashed lines = 2/η')
        axes[1].set(xlabel='Training NLL',ylabel='λmax',yscale='log',title='Sharpness versus training loss')
        axes[2].set(xlabel='Update before measurement',ylabel='ηλ / 2',title='Distance from the plain-GD quadratic threshold')
        axes[2].axhline(1,color='black',ls='--');axes[2].axvline(750,color='gray',ls=':')
        for ax in axes:ax.legend(fontsize=7)
        save(fig,folder,'full_batch');images.append('full_batch')
    mini=[r for k,r in runs.items() if k.startswith('mini_')]
    if mini:
        fig,axes=plt.subplots(1,2,figsize=(15,5),layout='constrained')
        for r in mini:
            c=r['config'];threshold=2*(1+c['beta1'])/(1-c['beta1'])
            total=r['history'][-1]['completed_steps'];warm=c['warmup_steps'] if c['warmup_steps'] is not None else int(total*c['warmup_percent'])
            measured=[h for h in r['history'] if PREFIX+'eta_lambda_pre' in h and h['optimizer_step']>=warm]
            if not measured:continue
            good=[h for h in measured if h.get(PREFIX+'residual_pre',float('inf'))<=.1]
            ratio=[h[PREFIX+'eta_lambda_pre']/threshold for h in good]
            label=r['label'].removeprefix('mini_')
            x=np.array([h['optimizer_step']*c['batch_size']*1024/1e6 for h in measured])
            y=[h[PREFIX+'eta_lambda_pre']/threshold for h in measured]
            axes[0].plot(x,y,alpha=.65,lw=1.2,label=label)
            if ratio:
                axes[1].scatter(len(rows),np.median(ratio),s=35)
            row=dict(label=r['label'],kind='minibatch',beta1=c['beta1'],threshold=threshold,
                     final_loss=r['history'][-1].get('val_loss'),measured=len(measured),reliable=len(good),
                     median_stability_ratio=float(np.median(ratio)) if ratio else None,
                     max_solver_residual=max(h.get(PREFIX+'residual_pre',float('inf')) for h in measured))
            rows.append(row)
            if r['label']=='mini_base' and ratio:
                findings.append(f"Minibatch baseline: median ηλpre/38 after warmup is {np.median(ratio):.3f}; "
                                 f"{len(good)}/{len(measured)} readings have residual ≤0.1. "
                                 'The classical threshold is a frozen-quadratic comparison, not a guarantee for changing minibatch Adam.')
        axes[0].set(xlabel='Training tokens (millions); warmup excluded',ylabel='η λpre / [2(1+β₁)/(1−β₁)]',
                    yscale='log',title='Preconditioned curvature in the optimizer’s coordinates')
        minirows=[r for r in rows if r['kind']=='minibatch']
        # Use a separate categorical plot so all 18 single-knob changes remain readable.
        axes[1].clear()
        for i,row in enumerate(minirows):
            if row['median_stability_ratio'] is not None:axes[1].scatter(i,row['median_stability_ratio'])
        axes[1].set_xticks(range(len(minirows)),[r['label'].removeprefix('mini_') for r in minirows],rotation=90,fontsize=7)
        axes[1].set(yscale='log',ylabel='Median normalized stiffness',title='Post-warmup comparisons; residual ≤0.1')
        for ax in axes:ax.axhline(1,color='black',ls='--')
        if len(mini)<8:axes[0].legend(fontsize=7)
        save(fig,folder,'minibatch');images.append('minibatch')
        fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
        for ax,knob in zip(axes.flat,('learning_rate','batch_size','beta1','beta2','weight_decay','embedding_init_scale')):
            selected=[r for r in mini if r['label']=='mini_base' or r['label'].startswith(f'mini_{knob}_')]
            for r in selected:
                c=r['config'];threshold=2*(1+c['beta1'])/(1-c['beta1'])
                warm=c['warmup_steps'] if c['warmup_steps'] is not None else int(r['history'][-1]['completed_steps']*c['warmup_percent'])
                measured=[h for h in r['history'] if PREFIX+'eta_lambda_pre' in h and h['optimizer_step']>=warm]
                if not measured:continue
                x=[h['optimizer_step']*c['batch_size']*1024/1e6 for h in measured]
                y=[h[PREFIX+'eta_lambda_pre']/threshold for h in measured]
                is_base=r['label']=='mini_base'
                ax.plot(x,y,label='Baseline' if is_base else f'{c[knob]:g}',
                        **({'color':'black','ls':'--'} if is_base else {}))
            ax.axhline(1,color='gray',ls=':')
            ax.set(title=knob.replace('_',' '),xlabel='Training tokens (millions)',yscale='log',ylabel='Normalized ηλpre')
            ax.legend(fontsize=7)
        save(fig,folder,'hyperparameter_traces');images.append('hyperparameter_traces')
        lookup={r['label']:r for r in rows}
        base=lookup.get('mini_base')
        high=lookup.get('mini_learning_rate_0.01')
        if base and high and base['median_stability_ratio'] is not None and high['median_stability_ratio'] is not None:
            findings.append(f"At the same approximately 197M-token budget, raising LR from 0.003 to 0.01 changes "
                f"median normalized stiffness from {base['median_stability_ratio']:.3f} to {high['median_stability_ratio']:.3f}, "
                f"but validation loss from {base['final_loss']:.5f} to {high['final_loss']:.5f}. "
                'Proximity to the classical threshold is not itself a validation-quality objective.')
    models=[
        'Think in dimensionless stiffness ηλ, not λ alone. For plain GD on a fixed quadratic, stability requires ηλ<2; '
        'halving η doubles the allowed λ. Compare the before/after-750 curves to test whether the network adapts to that boundary.',
        'The loss landscape can react to the optimizer. A lower LR does not force an immediate fall in measured sharpness; '
        'training can move into sharper regions. “Smaller step” and “flatter solution” are different statements.',
        'For Adam, raw curvature uses the wrong ruler. Preconditioned curvature accounts for per-coordinate step sizes; '
        'the frozen-preconditioner threshold is 2(1+β₁)/(1−β₁), equal to 38 only when β₁=0.9. '
        'This sweep changes β₁, so it changes the comparison threshold too.',
        'An edge threshold is a diagnostic, not a speed limit for every nonlinear stochastic trajectory. '
        'Check the probe, warmup, solver residuals, clipping, and the eigenvector’s parameter-family mass before interpreting a spike.',
        'The full-batch 32-sequence, enlarged-embedding setup is an optimization diagnostic, not the usual language-modeling recipe. '
        'Its validation loss should not be ranked against the minibatch runs as if their training data and budgets matched.',
    ]
    write_report(folder,'Problem 3: Edge of stability',len(runs),22,findings,models,images,rows)


def diagonal_fraction(energy):
    e=np.array(energy['per_probe']);fractions=np.trace(e,axis1=1,axis2=2)/e.sum(axis=(1,2))
    return float(fractions.mean()),float(fractions.std(ddof=1)/len(fractions)**.5)


def p4(folder):
    runs=load(folder);rows=[];findings=[];images=[]
    looks=sorted([r for k,r in runs.items() if k.startswith('a-adamw-')],key=lambda r:r['step'])
    if looks:
        fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
        for name in looks[0]['families']:
            axes[0].plot([r['tokens']/1e6 for r in looks],[r['families'][name]['lambda_max'] for r in looks],'o-',label=name)
        axes[0].plot([r['tokens']/1e6 for r in looks],[r['lambda_max'] for r in looks],'k--',label='Global λmax')
        for r in looks:
            row=dict(label=r['label'],kind='checkpoint',step=r['step'],lambda_max=r['lambda_max'],lambda_min=r['lambda_min'],
                     top_residual=r['top']['residuals'][0],bottom_residual=r['bottom']['residuals'][0])
            samples=r['hutchinson']['squared_per_param'];row['trH2_per_param']=float(np.mean(samples))
            rows.append(row)
        axes[1].errorbar([r['tokens']/1e6 for r in looks], [np.mean(r['hutchinson']['squared_per_param']) for r in looks],
                         yerr=[np.std(r['hutchinson']['squared_per_param'],ddof=1)/8**.5 for r in looks],fmt='o-')
        for partition in ('family','layer'):
            for random in (False,True):
                key='random_energy' if random else 'energy'
                stats=[diagonal_fraction(r[key][partition]) for r in looks]
                axes[2].errorbar([r['tokens']/1e6 for r in looks],[v[0] for v in stats],yerr=[v[1] for v in stats],
                                 fmt='o--' if random else 'o-',label=partition+(' random, matched sizes' if random else ' actual'))
        axes[0].set(yscale='log',ylabel='Top block eigenvalue',title='Which parameter family is sharpest?');axes[0].legend(fontsize=7)
        axes[1].set(yscale='log',ylabel='tr(H²)/d',title='Total curvature energy per parameter')
        axes[2].set(ylabel='Within-block Frobenius-energy fraction',title='Structure beyond a same-size random partition');axes[2].legend(fontsize=7)
        for ax in axes:ax.set_xlabel('Training tokens (millions)')
        save(fig,folder,'curvature_and_blocks');images.append('curvature_and_blocks')
        last=looks[-1];sharpest=max(last['families'],key=lambda name:last['families'][name]['lambda_max'])
        findings.append(f"Latest measured checkpoint ({last['tokens']/1e6:.1f}M tokens): λmax={last['lambda_max']:.4g}, "
                        f"λmin={last['lambda_min']:.4g}; sharpest measured family is {sharpest}. "
                        f"Top/bottom residuals: {last['top']['residuals'][0]:.3g}/{last['bottom']['residuals'][0]:.3g}.")
        for partition in ('family','layer'):
            real,se=diagonal_fraction(last['energy'][partition]);null,nse=diagonal_fraction(last['random_energy'][partition])
            findings.append(f'{partition} blocks at the latest checkpoint capture {real:.1%}±{se:.1%} of Frobenius energy '
                            f'within blocks, versus {null:.1%}±{nse:.1%} for a random matched-size partition (probe SE).')
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        energy=np.array(last['energy']['layer']['per_probe']).mean(axis=0)
        im=axes[0].imshow((energy+energy.T)/2/energy.sum(),cmap='magma')
        fig.colorbar(im,ax=axes[0],label='Fraction of estimated ||H||²F')
        labels=last['energy']['layer']['blocks'];axes[0].set_xticks(range(len(labels)),labels,rotation=90,fontsize=7);axes[0].set_yticks(range(len(labels)),labels,fontsize=7)
        axes[0].set_title('Layer interactions: fraction of total curvature energy')
        layer_sizes={}
        for name,size in zip(last['names'],last['sizes']):
            import re
            match=re.search(r'layers\.(\d+)\.',name)
            if match:layer_sizes['L'+match[1]]=layer_sizes.get('L'+match[1],0)+size
        levels=[name for name in labels if name in layer_sizes]
        axes[1].bar(levels,[energy[labels.index(name),labels.index(name)]/layer_sizes[name] for name in levels])
        axes[1].set(ylabel='Within-layer ||Hbb||²F / parameters',title='Depth comparison, normalized for block size')
        save(fig,folder,'layer_structure');images.append('layer_structure')
        densities=[r for r in looks if r.get('density_runs')]
        if densities:
            fig,axes=plt.subplots(1,2,figsize=(15,5),layout='constrained')
            for r in densities:
                theta=np.concatenate([d['ritz'] for d in r['density_runs']]);weights=np.concatenate([d['weights'] for d in r['density_runs']])/len(r['density_runs'])
                width=max(float(np.sqrt(np.sum(theta**2*weights)))*.1,1e-5)
                bound=max(abs(theta.min()),abs(theta.max()))*1.05
                grid=np.unique(np.r_[np.linspace(-50*width,50*width,1000),-np.geomspace(width,bound,300),np.geomspace(width,bound,300)])
                density=np.sum(weights[:,None]*np.exp(-.5*((grid[None,:]-theta[:,None])/width)**2),axis=0)/(width*np.sqrt(2*np.pi))
                for ax in axes:ax.plot(grid,np.maximum(density,1e-30),label=f"{r['tokens']/1e6:.1f}M")
            axes[0].set_xscale('symlog',linthresh=.001)
            axes[1].set_xlim(-.02,.02)
            for ax in axes:ax.set(yscale='log',xlabel='Hessian eigenvalue',ylabel='Weighted Lanczos density per eigenvalue');ax.legend()
            axes[0].set_title('Full spectrum, including low-mass outliers');axes[1].set_title('Bulk near zero (fixed zoom)')
            save(fig,folder,'spectrum');images.append('spectrum')
    rescales=[r for k,r in runs.items() if k.startswith('b-rescale-')]
    trained=[r for k,r in runs.items() if k.startswith('b-trained-')]
    if rescales or trained:
        fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
        for i,r in enumerate(sorted(rescales+trained,key=lambda r:r['label'])):
            axes[0].scatter(i,r['lambda_max']);axes[1].scatter(i,r['validation_loss'])
            rows.append(dict(label=r['label'],kind='rescale' if r in rescales else 'trained_coordinates',
                lambda_max=r['lambda_max'],head_lambda=r['tensors']['lm_head.weight']['lambda_max'],
                validation_loss=r['validation_loss'],max_logit_change=r['max_logit_change'],
                top_residual=r['top']['residuals'][0]))
        labels=[r['label'].removeprefix('b-') for r in sorted(rescales+trained,key=lambda r:r['label'])]
        for ax in axes:ax.set_xticks(range(len(labels)),labels,rotation=90,fontsize=7)
        axes[0].set(yscale='log',ylabel='Global λmax',title='Sharpness in different parameter coordinates')
        axes[1].axhspan(2.925,2.931,color='green',alpha=.15,label='Assignment target');axes[1].legend()
        axes[1].set(ylabel='Validation NLL (all 1,000 rows)',title='Prediction quality under the same evaluation protocol')
        save(fig,folder,'coordinates');images.append('coordinates')
        for r in rescales:
            findings.append(f"{r['label']}: validation {r['validation_loss']:.6f} versus {r['validation_before']:.6f} before rescaling; "
                            f"λmax={r['lambda_max']:.5g}; maximum all-vocabulary logit change on the probe {r['max_logit_change']:.3g}.")
        base=next((r for r in trained if r['label']=='b-trained-coordinate_gain_1'),None)
        if base:
            for r in trained:
                factor=r['lambda_max']/base['lambda_max'];valid=2.925<=r['validation_loss']<=2.931
                findings.append(f"{r['label']}: global sharpness {factor:.2f}× the gain-1 control; "
                                f"validation {r['validation_loss']:.6f}; 2×-sharpness/target-loss criterion {'met' if factor>=2 and valid else 'not met'}.")
    continuations=[r for r in runs.values() if 'records' in r]
    if continuations:
        fig,axes=plt.subplots(1,3,figsize=(18,5),layout='constrained')
        for r in continuations:
            vals=[v for v in r['records'] if 'val_loss' in v];steps=[v for v in r['records'] if v['kind']=='step'];refresh=[v for v in r['records'] if v['kind']=='refresh']
            axes[0].plot([v['step']-1526 for v in vals],[v['val_loss'] for v in vals],label=r['label'])
            axes[1].plot([v['step']-1526 for v in steps],[v['top_fraction'] for v in steps],alpha=.6,label=r['label'])
            axes[2].plot([v['step']-1526 for v in refresh],[v['lambda_max']/v['heavy_ball_threshold'] for v in refresh],label=r['label'])
            change=vals[-1]['val_loss']-vals[0]['val_loss'];fraction=float(np.median([v['top_fraction'] for v in steps]))
            rows.append(dict(label=r['label'],kind='projection',validation64_change=change,median_top_gradient_fraction=fraction,
                             max_solver_residual=max(max(v['residuals']) for v in refresh)))
            findings.append(f"{r['label']}: 64-row validation change {change:+.5f} over 300 updates; "
                            f"median squared minibatch-gradient fraction in the held-fixed top subspace {fraction:.1%}.")
        for ax in axes:ax.set_xlabel('Continuation updates');ax.legend(fontsize=6)
        axes[0].set(ylabel='Validation NLL (fixed first 64 rows)',title='Which update directions make progress?')
        axes[1].set(ylabel='||Uᵀg||² / ||g||²',title='Gradient energy in the most recently refreshed basis')
        axes[2].set(ylabel='λmax / [2(1+β)/η]',yscale='log',title='SGD-momentum quadratic comparison');axes[2].axhline(1,color='black',ls='--')
        save(fig,folder,'subspaces');images.append('subspaces')
    models=[
        'The Hessian is a local stiffness map, not a map of all useful learning directions. '
        'A large eigenvalue means a small displacement changes the gradient quickly; it does not say that following that direction is the best route to lower validation loss.',
        'Sharpness depends on the ruler used for the parameters. Scaling final RMSNorm gains by c and the output head by 1/c leaves predictions unchanged, '
        'but changes block curvature. A training-time head coordinate W=gain·θ changes head Hessian curvature by gain² at a fixed physical model.',
        'The coordinate-training runs keep Adam moments, clipping, decay, and updates in physical weights W, storing θ=W/gain. '
        'This controlled experiment changes the parameter ruler while preserving the baseline update; it is not an optimization-quality improvement.',
        'Blocks describe coupling. Compare real block energy with a random partition of the same sizes before attributing a large within-block fraction to architecture. '
        'Normalize layer comparisons for block size; a larger block can contain more energy without being stiffer per parameter.',
        'Top eigendirections can be guardrails rather than the engine of progress. Compare full, top-only, and top-removed updates; '
        'also check basis refresh and gradient fractions. The current minibatch gradient, held-out probe gradient, momentum, and a stale eigenbasis are different objects.',
        'The projection experiments measure validation on 64 rows for speed, whereas the rescaling/quality tests use all 1,000 rows. '
        'Compare arms within a protocol; do not compare their absolute NLL values as though they used the same evaluation set.',
    ]
    write_report(folder,'Problem 4: Inside the Hessian',len(runs),31,findings,models,images,rows)


def analyze(root):
    root=Path(root)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15})
    for problem,fn in [('p3',p3),('p4',p4)]:
        folder=root/problem;folder.mkdir(parents=True,exist_ok=True);fn(folder)
    print(f"Reports: {root/'p3/report.html'} and {root/'p4/report.html'}",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'results')
    analyze(parser.parse_args().root)
