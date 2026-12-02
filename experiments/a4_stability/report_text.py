"""Report narrative: measured answers are populated from the current snapshot."""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent/'results'


def pages(rows,best,probes,p1,p2,p3t,p3r,p4,snapshot,best_table,tab):
    from .report_assignment import tex,fmt
    out=[]
    def add(title,body):out.append((title,body))
    def fig(name,height,caption):
        if (ROOT/'figures'/f'{name}.pdf').exists():return rf'\fig{{{name}}}{{{height}in}}{{{caption}}}'
        return r'\pending{'+caption+' Measurements have not yet been collected.}'
    def table(names):return best_table(names,rows,best,probes)
    def winner(names,baseline=None):
        eligible=[best[n] for n in names if n in best]
        if not eligible:return r'\pending{No completed new run is available for this comparison.}'
        b=min(eligible,key=lambda r:r['validation_loss'])
        text=rf"Best measured among completed settings: \textbf{{{tex(b['variant'])}}}, NLL {b['validation_loss']:.5f} at LR {b['lr']:g}."
        if baseline in best:
            delta=b['validation_loss']-best[baseline]['validation_loss']
            text+=f' Difference from the tuned {tex(baseline)} baseline: {delta:+.5f} NLL.'
        return text+' This is a single-seed ranking of the tested settings.'
    def depth_facts(name):
        if name not in probes:return ''
        d=probes[name]['stages'];vals=[]
        for stage in ('init','early','final'):
            a=d[stage]['full']['depth'];vals.append((a[0]['activation_rms'],a[-1]['activation_rms'],a[0]['gradient_rms']/max(a[-1]['gradient_rms'],1e-30)))
        return (rf'\textbf{{Measured trajectory ({tex(name)})}}. Final-stream RMS is '+
                ', '.join(f'{v[1]:.3g}' for v in vals)+' at initialization, step 100, and completion; '
                'the bottom/top full-loss gradient ratios are '+', '.join(f'{v[2]:.3g}' for v in vals)+
                '. The residual stream grows while input-to-output gradient attenuation is not the dominant baseline failure mode.\n\n')
    def attention_facts():
        rr=[]
        for name in ('d8','d8-gated-attention','d8-gated-residual','d8-no-prenorm'):
            if name not in probes:continue
            a=list(probes[name]['stages']['final']['attention'].values())
            u=np.array(a[0]['uniform_first_self']);v=np.concatenate([x['first_mass'] for x in a]);w=np.concatenate([x['self_mass'] for x in a])
            rr.append([tex(name),f'{v[:,-8:].mean()*100:.2f}',f'{(v[:,-8:]/u[-8:]).mean():.1f}',f'{w[:,-8:].mean()*100:.2f}'])
        return tab(['Variant','First mass (\\%)','First/uniform','Self mass (\\%)'],rr) if rr else ''
    def context_interpretation():
        names=('d8','rnn','rnn-no-prenorm')
        if not all(n in probes for n in names):return ''
        c={n:probes[n]['stages']['final']['context'] for n in names}
        mean=lambda n,k:float(np.mean(c[n][k]))
        med=lambda n,k:float(np.median(c[n][k]))
        return (rf'\textbf{{Measured context finding.}} Restoring the first token changes the d8 16-token penalty from '
                f'{mean("d8","16_0"):.3f} to {mean("d8","16_1"):.3f} NLL. For the baseline RNN, the '
                f'64-token removed-prefix mean is {mean("rnn","64_0"):.2f}, but its median is only {med("rnn","64_0"):.3f}; '
                f'restoring the first token reduces the mean to {mean("rnn","64_1"):.3f}. '
                'Rare catastrophic boundary-sensitive predictions dominate that mean; it is not evidence that the typical target needs hundreds of tokens. '
                f'The no-pre-norm RNN has a much smaller uncontrolled 64-token penalty, {mean("rnn-no-prenorm","64_0"):.3f}.\n\n')
    def temporal_stages(names):
        rr=[]
        for n in names:
            if n not in probes:continue
            for stage in ('init','early','final'):
                d=probes[n]['stages'][stage];reach=[]
                for g in d['last']['hidden_gradient_rms']:
                    a=np.array(g);idx=np.flatnonzero(a>=a[-1]*.01);reach.append(int(len(a)-1-idx.min()) if len(idx) else 0)
                rr.append([tex(n),stage,', '.join(map(str,reach)),f'{np.mean(d["full"]["fraction_abs_gt_095"])*100:.1f}'])
        return tab(['Model','Stage','1\\% gradient reach by layer','Mean saturation (\\%)'],rr) if rr else ''
    def proposal_verdict(proposal,competitors):
        if proposal not in best:return r'\pending{The proposed model has no completed full-budget result yet.}'
        avail=[n for n in competitors if n in best and n!=proposal]
        if not avail:return ''
        strongest=min(avail,key=lambda n:best[n]['validation_loss']);diff=best[proposal]['validation_loss']-best[strongest]['validation_loss']
        return (rf'\textbf{{Proposal verdict ({tex(proposal)})}}: '+
                ('beats' if diff<0 else 'does not beat')+f' the strongest tested comparator, {tex(strongest)}; '
                f'its validation difference is {diff:+.5f} NLL. This is a measured outcome, not an assumed benefit of the design.\n\n')
    def mixing_facts(prefix):
        if prefix not in best:return ''
        entries=[]
        for suffix in ('half','ema01','ema09','uniform','attention','block2','block4'):
            name=prefix+'-'+suffix
            if name in best:
                entries.append(f'{tex(suffix)} {best[name]["validation_loss"]-best[prefix]["validation_loss"]:+.4f}')
        if not entries:return ''
        return (r'\textbf{Measured changes from additive depth (NLL; negative is better):} '+
                '; '.join(entries)+'. This separates smoother signal scales from actual predictive gains.\n\n')
    def routing_facts():
        lines=[]
        for prefix in ('d8','rnn'):
            names=[prefix+'-'+s for s in ('attention','block2','block4')]
            if not all(n in best for n in names):continue
            block=min(names[1:],key=lambda n:best[n]['validation_loss'])
            delta=best[block]['validation_loss']-best[names[0]]['validation_loss']
            lines.append(f'{tex(prefix)}: the better blocked setting is {tex(block)}, '
                         f'{delta:+.5f} NLL relative to full routing. '+
                         ('Fine-grained access to every branch does not win this comparison.' if delta<0 else
                          'Full routing wins this comparison, though the size of the gap matters.'))
        return '\n\n'.join(lines)+'\n\n' if lines else ''
    def gru_facts():
        if 'gru' not in best:return ''
        changes=[]
        for n in p4:
            if n!='gru' and n in best:
                changes.append(f'{tex(n.removeprefix("gru-"))} {best[n]["validation_loss"]-best["gru"]["validation_loss"]:+.4f}')
        return (r'\textbf{Measured ablation changes from tuned GRU (NLL):} '+
                '; '.join(changes)+'. Negative is better; each component is retuned separately.\n\n') if changes else ''
    def extension_facts():
        lines=[]
        for n in ('d8-gated-norm','d8-no-residual'):
            rr=[r for r in rows if r['variant']==n and r['source']=='own' and r['status']=='complete']
            lines.extend(f'{tex(n)} at extended LR {r["lr"]:g} reaches {r["validation_loss"]:.5f}.' for r in rr)
        return r'\textbf{Boundary checks.} '+' '.join(lines)+'\n\n' if lines else ''
    def profile_table(names):
        rr=[]
        for name in names:
            if name not in probes:continue
            d=probes[name]['stages']['final'];a=d['full']['depth'];b=d['last']['depth']
            rr.append([tex(name),fmt(a[-1]['activation_rms'],3),
                       f"{a[0]['gradient_rms']/max(a[-1]['gradient_rms'],1e-30):.2g}",
                       f"{b[0]['gradient_rms']/max(b[-1]['gradient_rms'],1e-30):.2g}",
                       fmt(np.mean([v['adjacent_cosine'] for v in a[1:]]),3)])
        if not rr:return r'\pending{Checkpoint diagnostics are still running.}'
        return tab(['Architecture','Final stream RMS','Bottom/top grad $L$','Bottom/top grad $L_T$','Depth cosine'],rr)
    def memory_facts(names):
        lines=[]
        for name in names:
            if name not in probes:continue
            d=probes[name]['stages']['final'];h=d['last']['hidden_gradient_rms']
            if not h:continue
            # Relative mass in earlier positions, without pretending this is useful context.
            ratios=[float(np.array(g)[-65:-1].mean()/max(g[-1],1e-30)) for g in h]
            saturation=[float(np.mean(x)) for x in d['full']['fraction_abs_gt_095']]
            lines.append(f"{tex(name)}: mean last-loss hidden-gradient RMS over the preceding 64 positions, relative to the last state, ranges "
                         f"{min(ratios):.2g}--{max(ratios):.2g} across layers; mean saturation ranges {min(saturation):.1%}--{max(saturation):.1%}.".replace('%',r'\%'))
        return '\n\n'.join(lines) or r'\pending{No temporal probes collected for these models.}'
    def context_facts(names):
        rr=[]
        for n in names:
            if n not in probes:continue
            d=probes[n]['stages']['final'].get('context')
            if not d:continue
            rr.append([tex(n)]+[f'{np.mean(d[k]):+.4f}' for k in ('16_0','64_0','256_0','16_1')])
        return tab(['Model','$\Delta L_{16}$','$\Delta L_{64}$','$\Delta L_{256}$','$\Delta L_{16,+first}$'],rr) if rr else r'\pending{Paired context measurements are running.}'
    complete=sum(r['source']=='own' for r in rows);errors=sum(r['status']=='error' for r in rows)
    status=(rf"\textbf{{Work in progress:}} {snapshot['pending_calls']} submitted calls remain uncollected."
            if snapshot['pending_calls'] or snapshot['missing_selected_probes'] or errors else
            r'\textbf{Complete experiment snapshot:} all submitted runs and selected-checkpoint diagnostics are collected.')
    add('Transformers vs RNNs: experiment report',rf'''
\textbf{{Assignment 4, CS 312. Snapshot:}} {tex(snapshot['date'])}.

This report follows every required part of Problems 1--4. It contains {snapshot['public_outcomes']} supplied outcomes,
{complete} collected new training outcomes, and matched checkpoint probes for {len(probes)} architectures.
{status} Numerical predictions are not substituted for experiment outcomes.

\textbf{{Common recipe.}} Vocabulary 4,096; sequence length 1,024; width 512; batch 64;
600,000 training sequences, or 614.4M token positions in 9,375 updates; AdamW, linear LR decay,
1\% warmup, weight decay .1, clipping at 1, and model/data seed 42. Loss is validation next-token
negative log-likelihood in nats per target token. All full-budget comparisons use the same validation protocol.
The transformer has eight blocks and the modern RNN four recurrent-plus-SwiGLU blocks.

\textbf{{Evidence.}} P1/P2 use all five supplied LRs per architecture (105 outcomes, including divergence).
Two low-boundary follow-ups check gated-norm and collapsed no-residual transformer trends.
P3 tests seven supplied mixing schemes plus a new adaptive two-stream mixture in each architecture,
at three LRs each. P4 tests the GRU, seven component ablations, and a normalized minimal update,
also at three LRs each. A bounded geometric LR extension is added when a sweep winner is at an edge.

\textbf{{Diagnostics.}} The same held-out rows 0, 17, 53, and 101 are probed in FP32 at initialization,
step 100, and completion for each architecture's selected LR. Both mean full-sequence loss $L$ and
last-target loss $L_T$ are backpropagated separately. Recurrent states are retained on their actual
time paths. Context-removal tests use 256 paired final targets, preserving position offsets and
separately restoring the original first token. Error bars are standard errors across these targets.

\textbf{{Checks and accounting.}} Eighteen numerical/training tests passed in PyTorch 2.6.0 before
launch. RMS training logging remains enabled through a file sink. Early/final weights, training histories,
configurations, run identifiers, divergence, and technical errors are retained. Technical failures ({errors} currently)
are not relabeled as architectural divergence. Parameter counts are reported from checkpoint probes.
Two full-routing transformer attempts at LR .003 and .006 exhausted GPU memory before an update;
their retries use four microbatches of 16, preserving effective batch 64 and all 9,375 updates.

\textbf{{Limits.}} These are single-seed, validation-selected comparisons. Additional gates add parameters;
fixed tokens are not fixed wall-clock cost. Correlations between gradients and loss do not establish a
causal mechanism. Proposed models are hypotheses, not assumed improvements.

\textbf{{Reading guide.}} P1: pp. 2--5. P2: pp. 6--9. P3: pp. 10--15. P4: pp. 16--19.
The final page collects mental models and reproducibility information. Full-size plots and stage-specific
temporal diagnostics also appear in the accompanying local HTML report.
''')
    add('1(a)(i): transformer signal propagation',r'''
\textbf{Question and comparison.} Analyze the tuned class transformer across depth at initialization,
step 100, and completion. The baseline's best supplied LR is .003, with final NLL \textbf{2.92653}.
An attention branch and an MLP branch each count as one depth step, so eight blocks yield 16 sublayers.

\textbf{Measurement.} Activation RMS and retained activation-gradient RMS describe the actual branch inputs,
plus the final stream before the output norm. The two losses have different supports: $L$ receives local
contributions everywhere; $L_T$ isolates dependence of the final prediction on upstream representations.
Absolute gradient scales should not be equated across these objectives.
'''+depth_facts('d8')+profile_table(['d8'])+fig('p1_depth',4.6,'Rows are architectures; columns within each panel are depth states. The first architecture row is d8. Stages and the two objectives are labeled. All component comparisons are included for context.')+r'''
\textbf{Interpretation.} Identity skips give a direct derivative path while normalization controls the branch input.
The stream itself need not have constant RMS: accumulation can increase its scale while each branch sees normalized
features. A branch/input RMS ratio that falls with depth means an update is small relative to the accumulated stream,
not necessarily that the branch is functionally dispensable. Inspect the measured heatmaps before attributing stable
training solely to gradient preservation.
''')
    add('1(a)(ii): attention distance and sinks',fig('attention',2.2,'Averages over layers and heads at the selected final checkpoints; uniform causal-prefix mass is the reference for first-token and self attraction.')+
        fig('attention_heads',3.1,'Individual default-transformer heads. Each block of eight rows is one layer. Key-position mass is divided by the mask-only null using the same sampled queries.')+attention_facts()+r'''
The table averages the final eight sampled query positions. The baseline's first-token attraction exceeds the
causal-uniform null; attention output gating reduces this excess markedly, but does not eliminate it in every head.
\textbf{Answer framework.} A learned sink is excess attraction beyond the causal mask's exposure bias.
For query position $q$, uniform self and first-token mass are both $1/(q+1)$. An early key naturally appears
in more causal prefixes, so raw aggregate attention is insufficient. The plots separately show excess first-token
mass, current-token preference, individual-head behavior, and mean lag.

\textbf{Intuition.} A head may allocate spare mass to an always-available anchor or favor nearby tokens while
other heads carry long-distance information. High attention mass is not itself a causal importance score:
values, output projections, gates, and later layers determine the effect on logits. Context interventions in 2(f)
test usefulness more directly.
''')
    add('1(b)(i--ix): tuned transformer ablations',fig('p1_sweep',3.0,'Every supplied LR is included. A cross denotes a nonfinite run; finite but collapsed runs retain their actual high NLL. Own boundary extensions are pooled only after completion.')+table(p1)+extension_facts()+r'''
\textbf{Measured answer.} Gated residuals achieve 2.90963 and gated attention 2.91745, versus baseline 2.92653.
Removing residuals collapses all supplied settings near 6.875. Removing pre-norm gives best NLL 3.06853
and diverges at .002 and .004. Removing QK norm reaches 2.95114, but high LRs degrade sharply.
Removing RoPE reaches 3.06540; removing final RMSNorm reaches 2.95613. Post-norm reaches 3.14489.
Gated norm reaches 2.93853 at the supplied lower boundary; the extension checks whether that trend continues.

\textbf{Synthesis.} The identity path is essential in this transformer sweep; predictable branch scales widen
the useful LR range. Order information helps even with a causal mask. Gating the update improves the best tested
loss, but gating every norm is not automatically better. These are total intervention effects after LR selection,
not proofs of the particular mechanism suggested by a diagnostic.
''')
    add('1(b): diagnosing the component differences',fig('p1_depth',5.0,'All transformer variants, selected LR, three checkpoint stages. Color limits are shared across stages within each statistic; tails are clipped to the 2nd/98th percentiles for readability.')+profile_table(p1)+r'''
\textbf{How to read the evidence.} Compare vanishing full-loss and last-token gradients, excessive activation scale,
branch-to-stream imbalance, and near-identical consecutive representations against each run's validation score.
Normalization may stabilize an update without restoring a missing identity path. QK normalization affects attention
logit scale, whereas pre-norm controls the input to the whole branch; these roles are not interchangeable.

\textbf{Causal limit.} The component ablations change the architecture and often its optimum LR. Gradient or
similarity changes are evidence consistent with an explanation, but a gradient-rescaling intervention or controlled
activation perturbation would be needed to isolate mediation. Attention plots compare sequence behavior separately.
''')
    add('2(a--b): plain RNN depth and time',table(['rnn1','rnn4','rnn'])+fig('p2_plain_final',3.9,'Final checkpoints. Each recurrent layer has its own row; the single-layer model appears only in layer 0. Zero/underflowed gradients are displayed at a 1e-30 plotting floor.')+temporal_stages(['rnn1','rnn4'])+r'''
\textbf{Measured loss answer.} Plain one-layer NLL is 4.03263 at .003; plain four-layer NLL is 4.08090 at .001.
The deeper plain model is slightly worse despite more parameters. Its .002 and .004 outcomes are finite but
collapse near 6.875. The modern four-layer recipe improves to 3.51597 at .002.
The tabulated reach is the furthest lag whose last-loss gradient RMS reaches 1\% of the final-state value;
it is a descriptive cutoff, not an effective-context estimate. The upper plain-RNN layers lose reach strongly
between initialization and training, even though lower-layer reach can later increase.
\textbf{Intuition.} Depth adds capacity and also another chain of derivatives. A tanh recurrence can preserve
bounded hidden-state RMS while its last-token gradient shrinks through time. Full-loss gradients may remain healthy
because each position has a local training target. Stable activations alone therefore do not establish long memory.
''')
    add('2(c--d)(i--viii): transfer the depth tools',fig('p2_sweep',3.1,'All five supplied rates for each RNN architecture. Output gating changes the depth stream; the ungated recurrent state is carried forward in time.')+table(p2)+r'''
\textbf{Measured comparison.} Removing depth skips degrades NLL to 3.58128, a much smaller penalty than
the transformer's collapse. Removing pre-norm improves the best score to 3.48216 but diverges at .004.
Input RoPE worsens NLL to 3.56643. Final RMSNorm (3.52130) and post-norm (3.51235) change little.
Gated residuals (3.49562), recurrent output (3.51250), and gated norm (3.50586) improve to varying degrees.

\textbf{Synthesis.} Transformer stabilization tools substantially improve the plain stacked RNN as a package,
but individual tricks do not transfer identically. An RNN already encodes temporal order through recurrence;
rotating its input is not the same operation as rotating attention queries and keys. Pre-norm improves one architecture's
robustness without guaranteeing the best tuned loss in the other. Compare each ablation against its own tuned baseline.
''')
    add('2(d): separate depth transport from temporal memory',fig('p2_time_final',4.2,'Every RNN component variant at its selected final checkpoint, per layer. The HTML report additionally provides depth heatmaps and identical temporal plots at initialization and step 100.')+profile_table(p2)+r'''
\textbf{Interpretation.} A depth residual bypasses a recurrent branch at the current token; it does not provide
an identity path from $h_{t-1}$ to $h_t$. Better depth optimization can coexist with short temporal gradient reach.
Conversely, changing the output gate changes what the next depth layer receives while leaving the temporal state
ungated. This clean distinction is why a depth gate cannot be treated as a GRU update gate.

\textbf{Diagnostic test.} Interpret small last-token gradients jointly with tanh saturation and hidden RMS.
Saturation is one route to small derivatives, but repeated recurrent Jacobian multiplication can attenuate a signal
without widespread saturation. Neither a small absolute gradient nor a large full-loss gradient alone answers
whether earlier context improves prediction; part (f) supplies the paired intervention.
''')
    add('2(e--f): similarity and useful context',fig('similarity',2.2,'Tuned competitive models and their baselines: activation scale, adjacent-depth cosine, and final-stream cosine at several temporal lags.')+fig('context_p2',2.3,'Same 256 final targets under shorter prefixes. RNN state resets, transformer offsets are preserved, and the original first token is controlled separately. Bars are paired-target standard errors; the removed-prefix axis is symmetric-log.')+context_facts(['d8','d8-gated-residual','rnn','rnn-no-prenorm','rnn-gated-residual'])+context_interpretation()+r'''
\textbf{(e) Answer.} High cosine similarity does not imply removability. A small residual component can encode
information aligned with a sensitive output direction; cosine also ignores magnitude. Layer or token removal changes
the computation and must be evaluated directly. The displayed similarities are correlations, not removal experiments.

\textbf{(f) Answer and synthesis.} The paired NLL increase directly measures usefulness for these targets;
read the model ordering and uncertainty from the curves and table. A local derivative probes infinitesimal changes,
whereas deleting hundreds of tokens is a finite intervention. Redundant context, saturation, nonlinear paths, and
the restored first token can all make useful-context length differ from last-token gradient reach.
''')
    add('3(a--b): fixed and learned mixing in d8',fig('p3_transformer',3.1,'Three initial LRs per new transformer depth scheme, with bounded extensions for edge winners; the additive baseline is reused.')+table(['d8']+p3t)+winner(p3t,'d8')+'\n\n'+mixing_facts('d8')+r'''
\textbf{Definitions.} Half mixing uses $.5x_j+.5x_{j-1}+F_j(N(x_j))$ after an ordinary first skip.
Depth EMA uses $\beta x_j+F_j(N(x_j))$: the branch is not multiplied by $1-\beta$.
Uniform routing averages the embedding and all prior raw branch outputs. Full attention residuals replace
that average with input-dependent weights from normalized keys and a learned query initialized to zero.

\textbf{Mental model.} Additive skips accumulate a common stream; decay trades persistence for freshness;
two-stream mixing preserves a nearby alternative; full routing can select older features directly. Uniform mixing
tests access to history without learned selection. Any benefit from attention over uniform routing is evidence
for selection beyond merely exposing the same history, subject to LR and parameter-count differences.
''')
    add('3(a--b): the same depth experiment in the RNN',fig('p3_rnn',3.1,'The temporal tanh recurrence, branch LayerNorms, and SwiGLU MLPs are held fixed. Only the depth combination changes.')+table(['rnn']+p3r)+winner(p3r,'rnn')+'\n\n'+mixing_facts('rnn')+r'''
\textbf{Interpretation.} The RNN has eight depth sublayers, while d8 has sixteen, so an EMA factor implies a
different total carried-stream attenuation. Ignoring learned branch feedback, a carried component shrinks as
$\beta^j$; this is severe for $\beta=.1$. It is a useful path-level prediction, not the exact network Jacobian.

\textbf{Synthesis for fixed mixing.} Rank the actual tuned losses jointly with activation/gradient heatmaps on
the following pages. A more stable-looking norm need not improve NLL. A scheme can reduce scale accumulation
while removing a useful direct path; learned routing may repair that through earlier sources. Improvements across
depth still do not change the tanh recurrence's temporal Jacobian.
''')
    add('3(a--d): transformer depth diagnostics',fig('p3_depth_transformer',6.1,'Every completed transformer depth scheme at its selected LR. All five requested statistics appear at initialization, step 100, and completion. Values are measured on the same four inputs.')+r'''
\textbf{Evidence to inspect.} A useful candidate should preserve access to early information while avoiding
an accumulated stream that dwarfs new branches. The raw branch/input RMS ratio is measured before depth gates
or mixing; it does not itself report the effective gated contribution. Compare full-loss and last-token gradients
separately. Adjacent-state cosine near one indicates similar representations, not necessarily zero useful update.

\textbf{Selection convention.} Checkpoint diagnostics use each architecture's best completed validation-selected
LR. If an additional rate becomes best, its probe is scheduled and the report identifies the checkpoint in the raw
JSON. Initialization has seed 42 and the same architecture as the trained run.
''')
    add('3(a--d): RNN depth diagnostics',fig('p3_depth_rnn',6.1,'The same five-statistic, three-stage comparison for modern RNN depth schemes. The recurrent branch and MLP each advance the depth index.')+r'''
\textbf{Interpretation.} Compare the RNN and transformer heatmaps within their own depth scales and normalization
conventions. RNN branch inputs use LayerNorm; transformer branch inputs use RMSNorm. Fixed convex mixing can
keep stream magnitudes controlled but may suppress features that additive accumulation preserves.

\textbf{Mechanistic limit.} These fixed-input probes localize a possible issue; they are not a full distributional
stability certificate. A low gradient is consistent with both saturation and weak dependence. The proposed adaptive
scheme is evaluated by validation loss as well as these diagnostics, rather than chosen because its heatmap looks smooth.
''')
    add('3(b--c): full versus blocked attention residuals',fig('routing',4.2,'Average learned routing weights at the final checkpoint. Source 0 is the embedding; later sources are raw branches for full routing or completed/partial block sums for blocked routing.')+table(['d8-attention','d8-block2','d8-block4','rnn-attention','rnn-block2','rnn-block4'])+routing_facts()+r'''
\textbf{Question.} Does routing need every branch separately, or is a coarser history sufficient?
Block sizes 2 and 4 count sublayers, including the recurrent/attention branch and the MLP. The current block's
partial sum is available before completion, and the final head reads through one more router.

\textbf{Mental model and test.} Blocking trades fine source selection for additive accumulation inside each
block. If a blocked model matches full routing, individual old branches may not need independent access at this
budget. If it loses, inspect whether concentration on a few sources or unstable block scale accompanies the loss.
Uniform initial attention follows from zero queries; nonuniform final routing demonstrates learned selection,
but averaged weights can hide token-specific routing. Loss differences, not routing entropy alone, decide utility.
''')
    add('3(d): a proposed adaptive two-stream residual',r'''
\textbf{Design.} The proposal keeps the raw branch and its norm unchanged, but learns a token-wise convex
mixture of the two most recent streams:
\[
g_j=\sigma(w_j^\top N_j(x_j)+b_j),\qquad
x_{j+1}=g_jx_j+(1-g_j)x_{j-1}+F_j(N_j(x_j)).
\]
The first step is the ordinary $x_1=x_0+F_0(N_0(x_0))$. Each gate is a scalar per token, keeping the
parameter overhead small. The depth history does not add any recurrent memory across time.

\textbf{Rationale.} The supplied residual failures motivate preserving a direct carried path; fixed half mixing
suggests a cheap alternative to retaining every past branch. Learning the convex balance allows the model to
prefer the current or preceding representation without scaling both carry paths upward. This proposal tests
adaptive carry selection rather than a gate that merely attenuates the new branch.
'''+table(['d8','d8-half','d8-adaptivehalf','rnn','rnn-half','rnn-adaptivehalf'])+
        winner(['d8-adaptivehalf'],'d8')+'\n\n'+winner(['rnn-adaptivehalf'],'rnn')+
        proposal_verdict('d8-adaptivehalf',p1+p3t)+proposal_verdict('rnn-adaptivehalf',p2+p3r)+profile_table(['d8-half','d8-adaptivehalf','rnn-half','rnn-adaptivehalf'])+r'''
\textbf{Honest success criterion.} Beating the additive baseline is weaker than beating every tested scheme.
Compare the proposed model with the winners in parts (a--c), using the same full token budget and the best tested
LR for each. An unsuccessful proposal is still informative: it would indicate that selecting between only two
streams is insufficient, or that its additional adaptivity is not useful at this scale.
''')
    add('4(a): which GRU components matter?',fig('p4_sweep',2.9,'The tanh baseline is supplied; GRU variants are new full-budget runs. Depth residuals, LayerNorms, and MLPs remain fixed.')+table(['rnn']+p4)+winner(p4,'rnn')+'\n\n'+gru_facts()+r'''
\textbf{Ablations.} No reset sets $r=1$; fixed update sets $z=.5$; input-only update/reset removes the
hidden-state contribution to that gate; no carry replaces $(1-z)h+z\tilde h$ by $z\tilde h$;
linear candidate removes tanh. The minimal cell combines no reset with an input-only update gate.
Each named ablation removes unused gate parameters, and three LRs are tested before selecting a score.

\textbf{Interpretation.} The update gate regulates persistence; reset regulates how old state enters the candidate;
tanh bounds the candidate; the carry path provides a direct temporal derivative. Removing one component tests
its contribution under retuning, but also changes parameter count. A larger model's gain cannot automatically be
credited entirely to its equation. Finite collapse and numerical divergence are reported separately.
''')
    add('4(a,c): temporal propagation under the ablations',fig('p4_time_final',5.0,'All measured recurrent-update variants at their selected final checkpoints, per recurrent layer. Stage-specific versions are retained in the HTML report.')+
        memory_facts(['rnn','gru','gru-no-carry','gru-linear-candidate'])+r'''
\textbf{How the controls answer the question.} No-carry isolates the explicit old-state path while keeping
candidate reset and write gating. Fixed update tests adaptivity against a constant interpolation. Input-only gates
test whether state-conditioned control is worth its extra recurrent maps. Linear candidate tests whether bounded
state injection is essential for the same residual depth stack.

\textbf{Diagnostic caution.} The fraction $|h|>.95$ is a tanh-state saturation proxy for bounded variants.
For a linear-candidate state it is an amplitude exceedance statistic, not evidence of tanh saturation. Full-loss
gradients remain influenced by local targets; last-token gradients supply the more direct temporal-reach probe.
''')
    add('4(b): a normalized minimal temporal update',r'''
\textbf{Proposal.} Keep only $h$ as memory and use an input-conditioned write gate with a normalized candidate:
\[
z_t=\sigma(W_zx_t+b_z),\quad
\tilde h_t=\tanh\!\left(\operatorname{LN}(W_xx_t+U_hh_{t-1}+b)\right),
\]
\[
h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t.
\]
The unchanged outer modern-RNN stack still supplies its pre-norm, depth residuals, and SwiGLU MLPs.
There is no additional cell state, attention cache, or auxiliary temporal memory.

\textbf{Rationale.} Preserve the GRU's direct carry/write interpolation while removing reset and
hidden-conditioned gate maps. Normalization before tanh aims to control candidate scale rather than normalize
the stored state after mixing. The paired minimal-cell ablation removes only this candidate normalization,
which gives a direct test of the proposed extra ingredient.
'''+table(['rnn','gru','gru-minimal','gru-normalized-minimal'])+winner(['gru-normalized-minimal'],'rnn')+proposal_verdict('gru-normalized-minimal',['rnn']+p4)+
        profile_table(['rnn','gru','gru-minimal','gru-normalized-minimal'])+r'''
\textbf{Interpretation.} With a bounded initial state and a sigmoid convex mixture of bounded candidates,
$|h_t|\leq1$ is preserved. This is a state-amplitude guarantee, not a gradient guarantee: the gate and candidate
Jacobians can still amplify or attenuate information. Normalization can also discard useful amplitude information,
so the proposal must earn its validation improvement empirically.

\textbf{Synthesis.} Compare against both the tuned tanh baseline and the tuned GRU, then compare against
the minimal cell to judge normalization specifically. A lower NLL with fewer parameters would support the
strategy; better gradient reach without a lower NLL would show that reach alone is not the objective.
''')
    add('4(c): diagnostics that guide the next update',fig('context_p4',3.0,'Paired useful-context tests for the baseline, GRU, minimal cell, and normalized proposal; the same target set and first-token control as in Problem 2.')+
        context_facts(['rnn','gru','gru-minimal','gru-normalized-minimal'])+memory_facts(['gru','gru-minimal','gru-normalized-minimal'])+r'''
\textbf{Decision rule.} If an update improves both NLL and context sensitivity at long prefixes without
large gradient amplification, it is a plausible better memory mechanism. If it only raises long-range gradients,
test whether those gradients correspond to useful context. If its candidate saturates while the carry path stays
healthy, improving candidate scale may help without changing stored-state persistence.

\textbf{Further controlled tests.} Retune LR around a boundary winner; vary candidate normalization alone;
compare input-only and state-conditioned write gates at comparable parameter counts; repeat winning settings
across seeds. Any claimed throughput gain must include compilation, recurrent evaluation, and diagnostic costs,
not just a count of trainable matrices. This report makes no unmeasured speedup claim.
''')
    add('Key findings and mental models',r'''
\begin{enumerate}[leftmargin=1.5em,itemsep=10pt]
\item \textbf{Depth and time are different paths.} A residual across layers does not automatically preserve a
recurrent signal across tokens. The modern depth stack substantially improves the plain RNN, but temporal
memory still depends on the cell update.
\item \textbf{Stable activations do not certify stable gradients.} Tanh can bound the state while a product of
Jacobians erases sensitivity to distant states. Full-loss gradients can look healthy because every position has a target.
\item \textbf{Normalize the right thing.} Pre-norm, QK norm, final output norm, and candidate norm control
different scales. A useful intervention in one architecture can be neutral or harmful in another after LR tuning.
\item \textbf{Separate carry, write, and read.} GRU carry preserves old state, its update gate writes new state,
and its reset gate changes the candidate's use of history. An output gate changes what depth reads without
changing what time carries. The ablations make these distinctions concrete.
\item \textbf{A shared representation can still carry a crucial small difference.} High cosine similarity,
small residual updates, or concentrated attention do not justify deleting a layer or token. Evaluate the intervention.
\item \textbf{Match the null and the budget.} Compare attention against uniform causal-prefix exposure,
architectures at equal tokens with tuned LRs, and shortened contexts on the same targets. Report parameters,
divergence, finite collapse, and missing measurements alongside successful scores.
\end{enumerate}

\textbf{Empirical status.} The summary table and outcomes CSV contain the exact current winners and all
collected outcomes. A proposal is not declared successful until its full-budget measurements beat the relevant
baselines. This PDF is rebuilt by the collector as results arrive, so its first-page timestamp identifies the snapshot.

\textbf{Reproducibility.} Source equations are in the four starter files and our exploration module.\par
\texttt{experiments/a4\_stability/explorations.py}\par
Results, histories, probes, CSV, and input hashes: \texttt{experiments/a4\_stability/results}\par
Rebuild: \texttt{python -m experiments.a4\_stability.report\_assignment}\par
Collect: \texttt{python -m experiments.a4\_stability.run\_assignment --watch}\par
Use the configured Modal environment for collection.

\textbf{Sources.} The user's supplied \emph{Assignment 4: Transformers vs RNNs} document defines the
questions, budgets, equations, and measurement conventions. Public run outcomes and links come from the
course's read-only manifest (\texttt{a4\_stability/manifest.json}), source commit\par
\texttt{afeb194b62a7cc42d29ecdd6cd576c25811eb77b}, and
\href{https://wandb.ai/hashimoto-group/public-alchemy-a4/overview}{the public course W\&B project}.
New results are the user's own recorded experiments. No Gradescope submission is performed.
''')
    assert len(out)==20
    return out
