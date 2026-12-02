"""A4 plots and a question-by-question PDF/HTML report from measured results."""
import csv,hashlib,html,json,math,os,subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
os.environ.setdefault('MPLCONFIGDIR','/tmp/a4-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent/'results'
FIG=ROOT/'figures'
STAGES=('init','early','final')


def read(path):return json.loads(Path(path).read_text())
def finite(x):return x is not None and math.isfinite(x)
def tex(s):return str(s).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')
def fmt(x,n=4):return f'{x:.{n}f}' if x is not None else 'pending'


def load():
    public=read(ROOT/'public_manifest.json')['runs']
    rows=[dict(r,source='public') for r in public]
    for path in sorted((ROOT/'training').glob('*.json')):
        d=read(path)
        rows.append(dict(d['spec'],source='own',status=d['status'],validation_loss=d['validation_loss'],seconds=d['seconds']))
    best={}
    for r in rows:
        if r['status']=='complete' and finite(r['validation_loss']):
            if r['variant'] not in best or r['validation_loss']<best[r['variant']]['validation_loss']:best[r['variant']]=r
    probes={}
    for path in sorted((ROOT/'probes').glob('*.json')):
        d=read(path);v=d['spec']['variant']
        if v in best and d['spec']['run_name']==best[v]['run_name']:probes[v]=d
    return rows,best,probes


def save(fig,name):
    for ext in ('pdf','png'):fig.savefig(FIG/f'{name}.{ext}',bbox_inches='tight',dpi=170)
    plt.close(fig)


def sweep_plot(rows,names,name,title):
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    allfinite=[r['validation_loss'] for r in rows if r['variant'] in names and finite(r.get('validation_loss'))]
    if not allfinite:plt.close(fig);return
    top=max(allfinite)+.15
    for i,v in enumerate(names):
        rr=sorted((r for r in rows if r['variant']==v),key=lambda r:r['lr'])
        if not rr:continue
        good=[r for r in rr if finite(r.get('validation_loss')) and r['status']=='complete']
        color=plt.get_cmap('tab20')(i%20)
        axes[0].plot([r['lr'] for r in good],[r['validation_loss'] for r in good],'o-',color=color,label=v)
        failed=[r for r in rr if r['status']=='nonfinite']
        axes[0].scatter([r['lr'] for r in failed],[top]*len(failed),marker='x',color=color)
        if good:
            b=min(good,key=lambda r:r['validation_loss'])
            axes[1].barh(i,b['validation_loss'],color=color)
            axes[1].text(b['validation_loss']+.02,i,f"{b['validation_loss']:.4f}",va='center',fontsize=8)
    axes[0].set(xscale='log',xlabel='Peak learning rate',ylabel='Final validation NLL',title='LR sweep; crosses = nonfinite')
    axes[0].legend(fontsize=6,ncol=2)
    axes[1].set_yticks(range(len(names)),names,fontsize=7);axes[1].invert_yaxis()
    axes[1].set(xlabel='Best tested final validation NLL',xlim=(0,top+.5),title=title)
    save(fig,name)


def depth_grid(probes,names,name):
    names=[n for n in names if n in probes]
    if not names:return
    fig,axes=plt.subplots(3,5,figsize=(14,8.5),layout='constrained')
    metrics=[('full','activation_rms','log10 activation RMS',True),('full','gradient_rms','log10 full-loss gradient',True),
             ('last','gradient_rms','log10 last-token gradient',True),('full','raw_branch_input_ratio','log10 branch/input RMS',True),
             ('full','adjacent_cosine','Adjacent-depth cosine',False)]
    for col,(objective,key,title,logged) in enumerate(metrics):
        arrays=[]
        width=max(len(probes[n]['stages']['final'][objective]['depth']) for n in names)
        for stage in STAGES:
            a=np.full((len(names),width),np.nan)
            for i,n in enumerate(names):
                for j,d in enumerate(probes[n]['stages'][stage][objective]['depth']):
                    x=d.get(key)
                    if x is not None:a[i,j]=np.log10(max(x,1e-20)) if logged else x
            arrays.append(a)
        vals=np.concatenate([a[np.isfinite(a)] for a in arrays]);lo,hi=(np.quantile(vals,.02),np.quantile(vals,.98)) if logged else (-1,1)
        for row,(stage,a) in enumerate(zip(STAGES,arrays)):
            ax=axes[row,col];im=ax.imshow(a,aspect='auto',vmin=lo,vmax=hi,cmap='viridis' if logged else 'coolwarm')
            ax.grid(False);ax.set(title=f'{stage}: {title}',xlabel='Depth state / sublayer index')
            ax.set_yticks(range(len(names)),names if col==0 else [],fontsize=6)
            fig.colorbar(im,ax=ax,shrink=.8)
    save(fig,name)


def temporal_plot(probes,names,name,stage='final'):
    names=[n for n in names if n in probes]
    if not names:return
    layers=max(len(probes[n]['stages'][stage]['full']['hidden_rms']) for n in names)
    if not layers:return
    fig,axes=plt.subplots(layers,4,figsize=(13,2*layers+1),squeeze=False,layout='constrained')
    keys=[('full','hidden_gradient_rms','Full-loss hidden gradient'),('last','hidden_gradient_rms','Last-token hidden gradient'),
          ('full','hidden_rms','Hidden RMS'),('full','fraction_abs_gt_095','Fraction |h| > 0.95')]
    for i,n in enumerate(names):
        d=probes[n]['stages'][stage];color=plt.get_cmap('tab20')(i%20)
        for col,(objective,key,title) in enumerate(keys):
            for layer,y in enumerate(d[objective][key]):
                yy=np.array(y,dtype=float)
                axes[layer,col].plot(np.arange(len(yy)),np.maximum(yy,1e-30) if col<2 else yy,color=color,label=n,lw=.8)
    for layer in range(layers):
        for col,(_,_,title) in enumerate(keys):
            axes[layer,col].set(title=f'Layer {layer}: {title}',xlabel='Time index t')
            if col<2:axes[layer,col].set_yscale('log')
    axes[0,0].legend(fontsize=6,ncol=2)
    save(fig,name)


def attention_plot(probes):
    names=sorted(n for n in probes if probes[n]['spec']['problem']==1)
    if not names:return
    fig,axes=plt.subplots(1,3,figsize=(11,3.7),layout='constrained')
    for name in names:
        d=probes[name]['stages']['final']['attention'];a=list(d.values());q=np.array(a[0]['query_positions']);u=1/(q+1)
        first=np.concatenate([x['first_mass'] for x in a]);own=np.concatenate([x['self_mass'] for x in a]);lag=np.concatenate([x['mean_lag'] for x in a])
        axes[0].plot(q,first.mean(0)/u,label=name)
        axes[1].plot(q,own.mean(0)/u,label=name)
        axes[2].plot(q,lag.mean(0),label=name)
    for ax in axes:ax.set_xlabel('Query position');ax.legend(fontsize=7)
    axes[0].set(ylabel='First-token mass / uniform-prefix mass',yscale='log',title='First-token attraction beyond the causal mask')
    axes[1].set(ylabel='Self mass / uniform-prefix mass',yscale='log',title='Current-token attention')
    axes[2].set(ylabel='Mean attended distance (tokens)',title='Attention distance')
    save(fig,'attention')
    if 'd8' in probes:
        d=probes['d8']['stages']['final']['attention'];a=list(d.values());q=np.array(a[0]['query_positions']);u=1/(q+1)
        fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
        for ax,k,title in zip(axes.flat,['first_mass','self_mass','mean_key_mass','lag_bin_mass'],['First-token attraction / uniform','Self attraction / uniform','Key attraction / mask-only null','Mass by lag bin']):
            if k in ('first_mass','self_mass'):
                z=np.concatenate([x[k] for x in a])/u;im=ax.imshow(np.log10(np.maximum(z,1e-6)),aspect='auto');ax.set_xlabel('Sampled query index');fig.colorbar(im,ax=ax,label='log10 ratio')
            elif k=='mean_key_mass':
                z=np.concatenate([x[k] for x in a]);null=np.array(a[0]['uniform_key_mass']);ratio=z/np.maximum(null,1e-12)
                im=ax.imshow(np.log10(np.maximum(ratio,1e-6)),aspect='auto');fig.colorbar(im,ax=ax,label='log10 ratio');ax.set_xlabel('Key position')
            else:
                bins=list(a[0][k]);z=np.stack([np.concatenate([x[k][b] for x in a]) for b in bins],axis=1)
                im=ax.imshow(z,aspect='auto');fig.colorbar(im,ax=ax,label='Attention mass');ax.set_xticks(range(len(bins)),bins,rotation=30)
            ax.set(title=title,ylabel='Layer/head index (8 heads per layer)');ax.grid(False)
        save(fig,'attention_heads')


def context_plot(probes,names,name):
    names=[n for n in names if n in probes and 'context' in probes[n]['stages']['final']]
    if not names:return
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for n in names:
        c=probes[n]['stages']['final']['context']
        for ax,first in zip(axes,(0,1)):
            arr=[np.array(c[f'{k}_{first}']) for k in (16,64,256,512)]
            ax.errorbar([16,64,256,512],[a.mean() for a in arr],yerr=[a.std(ddof=1)/len(a)**.5 for a in arr],marker='o',label=n)
    for i,ax in enumerate(axes):
        ax.set(xscale='log',xlabel='Recent context retained (tokens)',ylabel='Paired final-target NLL increase',title='Original first token '+('restored' if i else 'removed with prefix'));ax.axhline(0,color='black',lw=.7);ax.legend(fontsize=7)
        if i==0:ax.set_yscale('symlog',linthresh=.1)
    save(fig,name)


def routing_plot(probes):
    names=[n for n in ('d8-attention','d8-block2','d8-block4','rnn-attention','rnn-block2','rnn-block4') if n in probes]
    if not names:return
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for ax,n in zip(axes.flat,names):
        routes=list(probes[n]['stages']['final']['routing'].values());width=max(map(len,routes));a=np.full((len(routes),width),np.nan)
        for i,r in enumerate(routes):a[i,:len(r)]=r
        im=ax.imshow(a,aspect='auto',vmin=0,vmax=1);ax.set(title=n,xlabel='Available source index',ylabel='Router index');ax.grid(False);fig.colorbar(im,ax=ax)
    for ax in list(axes.flat)[len(names):]:ax.set_visible(False)
    save(fig,'routing')


def similarity_plot(probes):
    names=[n for n in ('d8','d8-gated-residual','rnn','rnn-gated-residual','rnn-no-prenorm') if n in probes]
    if not names:return
    fig,axes=plt.subplots(1,3,figsize=(11,3.7),layout='constrained')
    for n in names:
        d=probes[n]['stages']['final'];depth=d['full']['depth']
        axes[0].plot([x['activation_rms'] for x in depth],label=n)
        axes[1].plot(range(1,len(depth)),[x['adjacent_cosine'] for x in depth[1:]],label=n)
        vals=d['output_temporal_cosine'];axes[2].plot([int(k) for k in vals],list(vals.values()),'o-',label=n)
    axes[0].set(yscale='log',xlabel='Depth state',ylabel='Activation RMS')
    axes[1].set(xlabel='Depth state',ylabel='Adjacent-depth cosine')
    axes[2].set(xscale='log',xlabel='Position lag',ylabel='Final-stream temporal cosine')
    for ax in axes:ax.legend(fontsize=6)
    save(fig,'similarity')


def tab(headers,rows):
    return (r'\begin{center}\footnotesize\begin{tabular}{'+'l'+'r'*(len(headers)-1)+r'}\toprule '+' & '.join(headers)+r'\\\midrule'+'\n'+
            '\n'.join(' & '.join(map(str,r))+r'\\' for r in rows)+r'\bottomrule\end{tabular}\end{center}')


def best_table(names,rows,best,probes):
    rr=[]
    for n in names:
        b=best.get(n);outcomes=[r for r in rows if r['variant']==n]
        p=probes.get(n);count=p['stages']['final']['parameter_count']/1e6 if p else None
        rr.append([tex(n),f'{b["lr"]:g}' if b else '---',fmt(b['validation_loss'],5) if b else 'pending',
                   fmt(count,2),str(sum(r['status']=='nonfinite' for r in outcomes))+'/'+str(len(outcomes))])
    return tab(['Architecture','Best LR','Final NLL','Params (M)','Nonfinite/outcomes'],rr)


def _build():
    ROOT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    rows,best,probes=load()
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15})
    p1=sorted({r['variant'] for r in rows if r['problem']==1})
    p2=sorted({r['variant'] for r in rows if r['problem']==2})
    p3t=['d8-'+x for x in ('half','ema01','ema09','uniform','attention','block2','block4','adaptivehalf')]
    p3r=['rnn-'+x for x in ('half','ema01','ema09','uniform','attention','block2','block4','adaptivehalf')]
    p4=['gru','gru-no-reset','gru-fixed-update','gru-input-update','gru-input-reset','gru-no-carry','gru-linear-candidate','gru-minimal','gru-normalized-minimal']
    for names,key,title in [(p1,'p1_sweep','Transformer components'),(p2,'p2_sweep','RNN depth components'),
                            (['d8']+p3t,'p3_transformer','Transformer depth mixing'),(['rnn']+p3r,'p3_rnn','RNN depth mixing'),
                            (['rnn']+p4,'p4_sweep','Recurrent update ablations')]:sweep_plot(rows,names,key,title)
    for names,key in [(p1,'p1_depth'),(p2,'p2_depth'),(['d8']+p3t,'p3_depth_transformer'),(['rnn']+p3r,'p3_depth_rnn')]:depth_grid(probes,names,key)
    for stage in STAGES:
        temporal_plot(probes,['rnn1','rnn4','rnn'],'p2_plain_'+stage,stage)
        temporal_plot(probes,p2,'p2_time_'+stage,stage)
        temporal_plot(probes,['rnn']+p4,'p4_time_'+stage,stage)
    attention_plot(probes);similarity_plot(probes);routing_plot(probes)
    context_plot(probes,['d8','d8-gated-residual','rnn','rnn-no-prenorm','rnn-gated-residual'],'context_p2')
    context_plot(probes,['rnn','gru','gru-minimal','gru-normalized-minimal'],'context_p4')
    with (ROOT/'outcomes.csv').open('w',newline='') as f:
        keys=['problem','variant','run_name','source','lr','status','validation_loss','seconds','num_micro_batches','retry_error','url'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    jobs=read(ROOT/'jobs.json')
    folders={'training':'training','probe':'probes','public':'public'}
    pending=sum(not (ROOT/folders[j['kind']]/(j['name']+'.json')).exists() for j in jobs)
    snapshot=dict(date=datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),public_outcomes=sum(r['source']=='public' for r in rows),
                  own_outcomes=sum(r['source']=='own' for r in rows),best=best,diagnosed_variants=list(probes),
                  pending_calls=pending,missing_selected_probes=sorted(set(best)-set(probes)))
    (ROOT/'summary.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    write_report(rows,best,probes,p1,p2,p3t,p3r,p4,snapshot)
    from .audit_assignment import write_audit
    snapshot['completion']=write_audit()
    (ROOT/'summary.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    inputs=[p for p in ROOT.rglob('*.json') if p.name!='sources.json']
    (ROOT/'sources.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},indent=2)+'\n')


def build():
    import fcntl
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'.report-build.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _build()


def write_report(rows,best,probes,p1,p2,p3t,p3r,p4,snapshot):
    # Prose and page assembly are below; all measured values come from input JSON.
    from .report_text import pages
    contents=pages(rows,best,probes,p1,p2,p3t,p3r,p4,snapshot,best_table,tab)
    preamble=r'''\documentclass[10pt,letterpaper]{article}
\usepackage[margin=.62in,headheight=15pt,footskip=22pt]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern,microtype,graphicx,booktabs,amsmath,amssymb,xcolor,fancyhdr,enumitem}
\usepackage[colorlinks=true,urlcolor=teal,linkcolor=teal]{hyperref}
\definecolor{ink}{HTML}{19394B}\pagestyle{fancy}\fancyhf{}\lhead{\small CS 312: Assignment 4}\rhead{\small Transformers vs RNNs}\cfoot{\thepage}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}\setlength{\tabcolsep}{4pt}
\newcommand{\fig}[3]{\begin{center}\includegraphics[width=\linewidth,height=#2,keepaspectratio]{figures/#1.pdf}\par{\footnotesize #3}\end{center}}
\newcommand{\pending}[1]{\par\textcolor{orange!65!black}{\textbf{Pending evidence:} #1}\par}
\begin{document}
'''
    texparts=[];htmlparts=[]
    for i,(title,body) in enumerate(contents):
        texparts.append(('\\clearpage\n' if i else '')+r'{\LARGE\bfseries\color{ink}'+title+r'}\par'+body)
        htmlparts.append('<section><h2>'+html.escape(title)+'</h2><pre>'+html.escape(body)+'</pre></section>')
    source=preamble+'\n'.join(texparts)+r'\end{document}'
    (ROOT/'assignment4_report.tex').write_text(source)
    proc=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','assignment4_report.tex'],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if proc.returncode:raise RuntimeError(proc.stdout[-3000:])
    # HTML provides readable summary tables and every diagnostic plot in full size.
    table='<table><tr><th>Variant</th><th>Best LR</th><th>NLL</th><th>Source</th></tr>'+''.join(f'<tr><td>{html.escape(k)}</td><td>{v["lr"]:g}</td><td>{v["validation_loss"]:.5f}</td><td>{v["source"]}</td></tr>' for k,v in sorted(best.items()))+'</table>'
    pics=''.join(f'<h2>{p.stem.replace("_"," ")}</h2><img src="figures/{p.name}">' for p in sorted(FIG.glob('*.png')))
    (ROOT/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Assignment 4 results</title><style>body{font:16px/1.55 system-ui;max-width:1400px;margin:32px auto;padding:0 24px}img{width:100%}td,th{padding:5px 12px;border-bottom:1px solid #ccc}table{border-collapse:collapse}</style><h1>Assignment 4: Transformers vs RNNs</h1>'+f'<p>Snapshot {snapshot["date"]}: {snapshot["public_outcomes"]} public outcomes, {snapshot["own_outcomes"]} new outcomes, {len(probes)} architectures diagnosed.</p><p><a href="assignment4_report.pdf">Question-by-question PDF report</a> · <a href="outcomes.csv">All outcomes</a> · <a href="summary.json">Summary</a></p>'+table+pics)
    inputs=[p for p in ROOT.rglob('*.json') if p.name not in ('sources.json',)]
    (ROOT/'sources.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},indent=2)+'\n')
    print('Report:',ROOT/'assignment4_report.pdf',flush=True)

if __name__=='__main__':build()
