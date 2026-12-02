"""Render the A6 planning report from published aggregate measurements."""
import json
import os
import textwrap
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/a6-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .analysis import chunk_bootstrap, power_law, predict
from .quadratic_fit import plot_example

HERE = Path(__file__).resolve().parent
REF = HERE / "references"
OUT = HERE / "results"


def data(name):
    return json.loads((REF / (name + ".json")).read_text())


def build():
    OUT.mkdir(exist_ok=True)
    pdf = OUT / "generalization_study_overview.pdf"
    with PdfPages(pdf) as doc:
        def page(title, paragraphs, chart=None):
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(.08, .95, title, weight="bold", size=16, color="#143c52")
            y = .905
            for label, body in paragraphs:
                fig.text(.08, y, label, size=11, weight="bold", va="top", color="#156657")
                lines = textwrap.wrap(body, 96)
                fig.text(.08, y-.032, "\n".join(lines), size=10, va="top", linespacing=1.4)
                y -= .066 + len(lines)*.018
            if chart:
                chart(fig, y)
            fig.text(.08,.035, "CS 312    /    Generalization study overview",size=8)
            fig.text(.92,.035,str(doc.get_pagecount()+1),ha="right",size=8)
            doc.savefig(fig)
            plt.close(fig)

        page("68 GPU-hours for the generalization study", [
            ("What is ready", "P1(a), P2(a)(i), P2(b)(ii), P3(a) and P3(b) use released measurements. The following pages give their results. Other subparts describe the evidence still needed. The assignment is due November 19 at 1 pm Pacific."),
            ("Proposed spending ceilings", "Allow 2 GPU-hours for timing and validation overhead, 10 for P1 architecture comparisons, 12 for P2 regularization, 8 for P3 optimization, and 24 for P4 transfer and adaptation. Hold 12 for confirmations, failures and runtime overruns. Total 68. These are allocation decisions. Actual throughput determines how many comparisons fit."),
            ("Admission rule", "Time a representative job for each costly family on the intended hardware. Project the full cost from elapsed GPU time per update, update count, evaluation time and startup. Admit a comparison only if spent hours + remaining hours of active jobs + projected comparison cost fits its cap. Charge failed attempts and all GPU evaluations. Reconcile against billed usage after each wave."),
            ("Order and deadline", "Complete the free analyses first. Next cover prescribed comparisons across all four problems, then confirm central contrasts, then spend discretionary hours on the three exploration subparts. Keep a separate wall-clock ledger. With two GPUs, 68 GPU-hours takes at least 34 elapsed hours. If H hours remain and G devices are available, the effective ceiling is min(68, H × G), before queue delays."),
            ("Evidence and comparability", "Report final validation NLL in nats per next token on the same 1,000 disjoint chunks. The pool has 30.72M token slots per pass. More passes increase exposure while unique data stays fixed. Nearby or homologous regions can occur in both splits, limiting claims about transfer to new genomes. Selection on validation can make the selected score optimistic."),
            ("Confirmation and reporting", "Use one seed for selection, lock the recipe and compare the principal methods on a second paired seed. Match data order within each pair and vary it across fine-tuning repeats. P3(a) is exempt. Record both signed differences, actual GPU-hours, failed runs and missing comparisons. Two seeds provide a sensitivity check.")
        ])
        scale=data("parameter_scaling")["runs"]
        x=np.array([r["parameters"] for r in scale])
        loss=np.array([r["validation_nll"] for r in scale])
        fit=power_law(x,loss)
        def scaling(fig,y):
            a,b=fig.subplots(2,1);fig.subplots_adjust(top=y-.01,bottom=.11,hspace=.57)
            grid=np.geomspace(min(x),max(x))
            a.scatter(x/1e6,loss);a.plot(grid/1e6,predict(fit,grid))
            for r in scale:a.annotate(f"d{r['depth']}",(r['parameters']/1e6,r['validation_nll']))
            a.set(xlabel="Stored parameters (millions)",ylabel="Validation NLL")
            b.bar([r['depth'] for r in scale],[r['training_flops']/1e15 for r in scale])
            for r in scale:b.text(r['depth'],r['training_flops']/1e15,f"{r['epochs']} ep",ha='center',size=8)
            b.set(xlabel="Dense model depth",ylabel="Training PFLOPs")
        page("P1  Architecture",[
            ("(a) Parameter scaling · released", f"The descriptive fit gives L∞={fit['offset']:.4f}, exponent {fit['exponent']:.3f}. Returns diminish on the fitted curve. Measured NLL worsens from d6 to d7 and d9 to d10. D9 has the lowest measured NLL ({min(loss):.5f}). Epoch choices explain why training cost can fall as model size grows."),
            ("(b) MoE and (c) looping · prescribed comparisons", "The handout specifies three LR candidates for each of two architectures. Budget six selection cells and two selected-recipe repeats. Reuse dense controls where seed and data order match. Each subpart needs its own signed NLL difference against dense, unique parameter count and active compute estimate."),
            ("(d) Fixed-budget architecture · exploration", "Define one hypothesis and a parameter-matched dense control. Report the actual parameter mismatch and compute alongside paired losses. A comparison against d8 alone only answers the question if its parameter count matches.")
        ],scaling)
        rows=data("lr_wd_runs")['runs']
        output=OUT/'lr_wd.png'
        quad=plot_example(rows,output)
        win=min(rows,key=lambda r:r['validation_nll'])
        w=data("wd_tuning")['runs']
        wd={r['wd']:r['validation_nll'] for r in w}
        pos=[r for r in rows if r['wd']>0]
        z=np.log([r['wd']*r['lr'] for r in pos]);v=np.array([r['validation_nll'] for r in pos])
        product_error=np.mean((np.polyval(np.polyfit(z,v,2),z)-v)**2)**.5
        def surface(fig,y):
            ax=fig.add_axes([.04,.10,.92,y-.13]);ax.imshow(plt.imread(output));ax.axis('off')
        page("P2(a)  Norm control",[
            ("(i) LR × WD at 16 epochs · released", f"Lowest measured NLL {win['validation_nll']:.5f} occurs at WD {win['wd']:g}, {win['wd']/.1:g} times the earlier .1 reference. The log-product quadratic has in-sample RMSE {product_error:.5f}, versus {quad.rmse:.5f} for the six-coefficient surface. Product captures some structure but loses information. The more flexible surface also has more coefficients. The log fits use positive WD only."),
            ("(ii) Hyperball at 32 epochs · prescribed comparison", f"The supplied AdamW controls give {wd[.1]:.5f} at WD .1 and {wd[3.2]:.5f} at WD 3.2. Enter the selected Hyperball NLL alongside them. A readable fraction is (weak-control NLL − Hyperball NLL)/(weak-control NLL − tuned-control NLL). Zero matches the weak control and one recovers the entire tuned-control improvement. Report the underlying losses too.")
        ],surface)
        chunks=np.load(REF/'ensemble_chunks.npz')['e32_p0']
        k=np.arange(1,6);v=chunks.mean(axis=1);f=power_law(k,v)
        boot=chunk_bootstrap(chunks);ci=np.quantile(boot[0]-boot[-1],[.025,.975])
        inverse=np.polyfit(1/k,v,1)[1];short=power_law(k[:4],v[:4])
        def ensemble(fig,y):
            ax=fig.add_axes([.14,.12,.78,y-.16]);ax.plot(k,v,'o-',label='Released subset means')
            ax.plot(k,predict(f,k),'--',label='Power-law fit');ax.legend()
            ax.set(xticks=k,xlabel='Ensemble members',ylabel='Validation NLL')
        page("P2(b)  Dropout and ensembles",[
            ("(i) Dropout alone · prescribed comparison", "Three nonzero rates and the released zero-dropout control give four conditions. Keep every single-member score. The ensemble question depends on whether members make complementary errors as well as their individual losses."),
            ("(ii) Independent ensembles · released", f"All 31 nonempty subsets are represented in the per-chunk summaries. Averaging member probabilities before taking logs gives mean individual NLL {v[0]:.5f} and K=5 NLL {v[-1]:.5f}. The paired gain is {v[0]-v[-1]:.5f}, with a chunk-bootstrap 95% interval [{ci[0]:.5f}, {ci[1]:.5f}]. K members require about K times the training and forward compute of one. Archived predictions make this analysis free of GPU work."),
            ("Sensitivity of the ensemble limit", f"Fitted infinite-member NLL is {f['offset']:.5f} using K=1–5, {short['offset']:.5f} using K=1–4, and {inverse:.5f} using a fixed 1/K form. Extrapolation and member-seed uncertainty extend beyond the conditional chunk interval."),
            ("(iii) Composition · prescribed comparison", "A five-member bank at the selected dropout rate requires four additional members if its first member is retained. Count a confirmation member toward those four when seed and order match the bank protocol. Compare the improvement from K=1 to K=5 at each dropout setting, using the same chunks.")
        ],ensemble)
        schedules=data("schedules")['runs'];batches=data("batch_scaling")['runs']
        def optimization(fig,y):
            axes=fig.subplots(1,2);fig.subplots_adjust(top=y-.04,bottom=.13,wspace=.4)
            for name,rs in schedules.items():
                for horizon in (16,128):
                    matches=[r for r in rs if r['epochs']==horizon]
                    if matches:
                        h=min(matches,key=lambda r:r['validation_nll'])['history']
                        axes[0].plot([p['epochs'] for p in h],[p['validation_nll'] for p in h],label=f'{name} {horizon}')
            axes[0].legend(fontsize=7);axes[0].set(xlabel='Epoch',ylabel='Validation NLL')
            axes[1].plot([r['batch'] for r in batches],[r['validation_nll'] for r in batches],'o-')
            axes[1].set(xscale='log',xlabel='Batch (sequences)',ylabel='Validation NLL')
        page("P3  Optimization",[
            ("(a) Schedules · released", "At 16 epochs the selected linear schedule reaches 1.26135 versus 1.26566 for constant LR. At 128 epochs the order reverses (1.26581 versus 1.26045). Peak LR also varies in the selected histories. The endpoint loss alone cannot establish that sharpness caused the reversal."),
            ("(b) Batch size · released", "B=16 is best at 1.26238, close to B=64 at 1.26271. B=4096 reaches 1.39466. Both LR and WD vary with batch. At radius .05 the released directional curvature is 60.10 at B=16, 52.49 at B=256 and 170.81 at B=4096. A simple monotonic relationship between curvature and validation loss fails at the smaller batches."),
            ("(c) SAM · prescribed comparison", "Use a matched AdamW control and the same sharpness probe. Report validation NLL, sharpness and measured compute. SAM adds a gradient evaluation per update, so equal updates can have unequal cost."),
            ("(d) Optimizer choice · exploration", "Give one alternative optimizer its own hypothesis and matched comparison. Record both seed differences and the selection effort for each optimizer.")
        ],optimization)
        page("P4  Fine-tuning and sample efficiency",[
            ("(a) Full fine-tuning · prescribed factorial comparison", "The four supplied starting conditions crossed with three pass counts give 12 conditions before LR trials or confirmations. Plot final NLL against passes for each start, using the selected LR per cell. Compare gains against scratch at the same exposure. The text initialization transfers only the body, which affects interpretation."),
            ("(b) Effective samples · prescribed scaling analysis", "Four starts × four pool sizes give 16 conditions. Four are the 30k, 16-pass cells already counted in (a), leaving 12 additional conditions. Together (a) and (b) have 24 unique conditions before tuning. Keep unique samples and repeated exposure in separate columns. Read effective scratch samples by inverting the measured scratch curve at matched loss. Report a bound if the match falls outside its measured range."),
            ("(c) Adaptation · prescribed interventions", "Reuse the related-DNA full-adaptation control at exactly the same pool size and duration. Give WD changes, anchoring toward initial weights, head freezing and body freezing separate rows. Report trainable and stored parameters, NLL and measured cost. Both frozen configurations retain the entire network at inference."),
            ("(d) Transfer of a strategy · exploration", "Choose a single hypothesis from P1–3 and specify its full-fine-tuning control before looking at its result. With fixed pretrained weights, vary data order across repeats and pair each intervention with its control within each repeat."),
            ("Meaning of the comparisons", "The NLL evaluation measures held-out chunks from the course mixture. A smaller NLL at the same pool size indicates better within-mixture prediction. Relate the gain to extra compute and the already-paid pretraining cost. New fine-tuning outcomes are outstanding.")
        ])
    return pdf


if __name__ == "__main__":
    print(build())
