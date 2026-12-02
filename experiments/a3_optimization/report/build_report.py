"""Build the assignment PDF from saved measurements, without launching experiments.

Run from the repository root:
  python -m experiments.a3_optimization.report.build_report
Requires numpy, matplotlib, and pdflatex. Raw inputs are hashed in sources.json.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import hashlib
import json
import os
import shutil
import subprocess

os.environ.setdefault("MPLCONFIGDIR", "/tmp/a3-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "results"
FIG = HERE / "figures"
PREFIX = "logging/sharpness/"


def load(problem, name):
    return json.loads((ROOT / problem / f"{name}.json").read_text())


def escaped(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def table(headers, rows, align=None, size="small"):
    align = align or "l" + "r" * (len(headers) - 1)
    return (
        rf"\begin{{center}}\{size}\begin{{tabular}}{{{align}}}\toprule" + "\n"
        + " & ".join(headers) + r"\\\midrule" + "\n"
        + "\n".join(" & ".join(str(v) for v in row) + r"\\" for row in rows)
        + "\n" + r"\bottomrule\end{tabular}\end{center}"
    )


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def series(run, key):
    c = run["config"]
    h = [r for r in run["history"] if key in r]
    return (np.array([r["completed_steps"] * c["batch_size"] * 1024 / 1e6 for r in h]),
            np.array([r[key] for r in h]))


def extra_figures():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .16})
    FIG.mkdir(exist_ok=True)
    # A compact EMA comparison with an explicit time-matched reference.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    reference = load("p2", "schedule_linear")
    rx, ry = series(reference, "val_loss")
    for color, schedule in zip(plt.get_cmap("tab10").colors,
                               ("wsd0.0", "linear", "cos", "wsd0.2")):
        run = load("p2", "schedule_" + schedule)
        beta = .999 if schedule == "wsd0.0" else .9
        for key, style, suffix in [("val_loss", "-", "raw"),
                                   (f"val_ema{beta}_loss", "--", f"EMA {beta}")]:
            x, y = series(run, key)
            matched = {float(t): float(v) for t, v in zip(rx, ry)}
            regret = [v - matched[float(t)] for t, v in zip(x, y)]
            axes[0].plot(x, y, style, color=color, label=f"{schedule}: {suffix}")
            axes[1].plot(x, regret, style, color=color)
    axes[0].set(ylim=(2.88, 4.1), ylabel="Validation NLL", title="Raw and best tested EMA per schedule")
    axes[1].set(ylim=(-.15, .4), ylabel="NLL difference", title="Regret vs linear raw at the same tokens")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].axhline(0, color="black", lw=.8)
    for ax in axes:
        ax.set_xlabel("Training tokens (millions)")
    save(fig, "ema_comparison")

    # Clean full-batch plots; show raw training loss, too.
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), layout="constrained")
    for color, name, label in zip(plt.get_cmap("tab10").colors,
                                 ("full_base", "full_half", "full_double"),
                                 ("Fixed LR 0.01", "Halve at 750", "Double at 750")):
        r = load("p3", name)
        m = [h for h in r["history"] if PREFIX + "lambda_max" in h]
        x = np.array([h["optimizer_step"] for h in m])
        lam = np.array([h[PREFIX + "lambda_max"] for h in m])
        lr = np.array([h["learning_rate_applied"] for h in m])
        axes[0, 0].plot(x, lam, color=color, label=label)
        axes[0, 0].plot(x, 2 / lr, "--", color=color, alpha=.6)
        axes[0, 1].plot([h["train_loss"] for h in m], lam, color=color, label=label)
        axes[1, 0].plot(x, lr * lam / 2, color=color)
        axes[1, 1].plot([h["optimizer_step"] for h in r["history"]],
                        [h["train_loss"] for h in r["history"]], color=color, alpha=.75)
    axes[0, 0].set(yscale="log", ylabel=r"$\lambda_{\max}$", xlabel="Completed updates before probe",
                   title="Dashed: plain-GD threshold 2/LR")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(yscale="log", ylabel=r"$\lambda_{\max}$", xlabel="Training NLL", title="Sharpness versus loss")
    axes[1, 0].set(ylabel=r"$\eta\lambda_{\max}/2$", xlabel="Completed updates before probe")
    axes[1, 0].axhline(1, ls="--", color="black")
    axes[1, 1].set(ylabel="Training NLL", xlabel="Update", title="Loss on the same 32 sequences")
    for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
        ax.axvline(750, ls=":", color="gray")
    save(fig, "full_batch")

    r = load("p3", "mini_base")
    m = [h for h in r["history"] if PREFIX + "eta_lambda_pre" in h and h["optimizer_step"] >= 93]
    x = [h["optimizer_step"] * 65536 / 1e6 for h in m]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    axes[0].plot(x, [h[PREFIX + "eta_lambda_pre"] for h in m], "o-")
    axes[0].axhline(38, ls="--", color="black", label="Frozen-Adam threshold 38")
    axes[0].set(yscale="log", ylabel=r"$\eta_t\lambda_{\max}^{pre}$", title="Baseline, warmup excluded")
    axes[0].legend(fontsize=8)
    tx, ty = series(r, "train_loss")
    axes[1].plot(tx, ty, alpha=.25, lw=.5, label="Minibatch train")
    vx, vy = series(r, "val_loss")
    axes[1].plot(vx, vy, color="black", label="Validation")
    axes[1].set(ylim=(3, 5), ylabel="NLL", title="Loss improves below the nominal edge")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("Training tokens (millions)")
    save(fig, "mini_baseline")

    # Rescaling and coordinate training are deliberately separate comparisons.
    for kind, names, xvals in [
        ("manual", [f"b-rescale-{g}" for g in (.25, 1, 4, 16)], [.25, 1, 4, 16]),
        ("trained", [f"b-trained-coordinate_gain_{g}" for g in (.25, 1, 4, 16)], [.25, 1, 4, 16]),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
        for g, name in zip(xvals, names):
            p = ROOT / "p4" / f"{name}.json"
            if p.exists():
                d = load("p4", name)
                axes[0].scatter(g, d["lambda_max"], color="#176487", s=45)
                axes[0].scatter(g, d["tensors"]["lm_head.weight"]["lambda_max"], marker="x", color="#b35731")
            train = ROOT / "p4" / f"coordinate_gain_{g}.json"
            if kind == "trained" and train.exists():
                loss = load("p4", f"coordinate_gain_{g}")["history"][-1]["val_loss"]
                axes[1].scatter(g, loss, color="#176487", s=45)
            elif p.exists():
                axes[1].scatter(g, d["validation_loss"], color="#176487", s=45)
        axes[0].plot([], [], "o", color="#176487", label="Global")
        axes[0].plot([], [], "x", color="#b35731", label="Head block")
        axes[0].legend(fontsize=8)
        axes[0].set(yscale="log", ylabel="Top Hessian eigenvalue", title="Measured curvature")
        axes[1].axhspan(2.925, 2.931, color="green", alpha=.12, label="Assignment target interval")
        axes[1].set(ylabel="Validation NLL (1,000 rows)", ylim=(2.9245, 2.9315), title="Prediction quality")
        axes[1].legend(fontsize=8)
        for ax in axes:
            ax.set(xscale="log", xlabel="Scale c" if kind == "manual" else "Training head gain")
            ax.set_xticks(xvals, [str(v) for v in xvals])
        save(fig, kind)

    # This is a diagram of the intervention, never a fabricated result curve.
    fig, ax = plt.subplots(figsize=(10, 2.5), layout="constrained")
    ax.set_axis_off()
    ax.text(.5, .96, "Problem 4(c): experimental design — not measured performance",
            ha="center", va="top", fontsize=12, weight="bold")
    ax.text(.02, .5, "SGDM at 100M tokens\nzero momentum\nsame next 300 batches",
            va="center", bbox=dict(boxstyle="round,pad=.5", fc="#eaf1f5", ec="#176487"))
    for y, label in [(.73, r"Full: $g$"), (.45, r"Top only: $UU^\top g$"),
                     (.17, r"Removed: $(I-UU^\top)g$")]:
        ax.annotate(label, xy=(.30, .48), xytext=(.43, y),
                    arrowprops=dict(arrowstyle="<-", color="#176487"),
                    bbox=dict(boxstyle="round,pad=.35", fc="#f6f4ec", ec="#999"))
    ax.text(.77, .48, "Compare validation loss\nsubspace gradient energy\ncurvature / threshold\nbasis overlap",
            va="center", ha="center", fontsize=10)
    save(fig, "subspace_design")


def replacements():
    out = {}
    now = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%B %d, %Y, %I:%M %p %Z")
    out["DATE"] = now
    with (ROOT / "p1/measurements.csv").open() as f:
        cells = [r for r in csv.DictReader(f) if r["recipe"] == "baseline"]
    rows = [[r["x"], r["y"]] + [f"{float(r[k]):.4f}" for k in
            ("endpoint_a", "endpoint_b", "midpoint", "barrier")] for r in cells]
    # Two side-by-side tables retain every cell without shrinking the entire grid.
    heads = ["$x$", "$y$", "$L_A$", "$L_B$", "$L_{avg}$", "$B$"]
    out["P1TABLE"] = (r"\begin{minipage}[t]{.49\linewidth}" +
        table(heads, rows[:15], "rrrrrr", "scriptsize") + r"\end{minipage}\hfill"
        + r"\begin{minipage}[t]{.49\linewidth}" +
        table(heads, rows[15:], "rrrrrr", "scriptsize") + r"\end{minipage}")
    s = load("p2", "summary")
    out["SCHEDULETABLE"] = table(["Schedule", "Peak LR", "Final NLL", "Regret"],
        [[escaped(r["schedule"]), f'{r["peak_lr"]:.4f}', f'{r["final_loss"]:.5f}',
          f'{r["regret"]:+.5f}'] for r in s["schedules"]])
    out["EMATABLE"] = table(["Schedule", "Raw", r"$\beta=.9$", r"$\beta=.99$", r"$\beta=.999$"],
        [[escaped(r["schedule"]), f'{r["raw_loss"]:.5f}'] +
         [f'{r["ema_losses"][str(b)]:.5f}' for b in (.9, .99, .999)] for r in s["ema"]])
    out["DIPTABLE"] = table(["Dip", "LR floor", "Best regret", "After rewarm", "Final regret"],
        [[r["label"].replace("dip_", "").replace("_", " "), f'{r["depth_scale"]:.1f}',
          f'{r["min_intervention_regret"]:+.5f}', f'{r["regret_after_rewarm"]:+.5f}',
          f'{r["final_regret"]:+.5f}'] for r in s["dips"]])
    out["BUDGETTABLE"] = table(["Tokens (M)", "Best reference", "Ref. NLL", "Invsqrt regret", "SGDR regret"],
        [[f'{ref["steps"]*65536/1e6:.1f}', escaped(ref["label"].split("_")[-1]), f'{ref["loss"]:.5f}'] +
         [f'{next(v["regret"] for v in s["budgets"] if v["steps"]==ref["steps"] and v["schedule"]==sch):+.5f}'
          for sch in ("invsqrt", "sgdr2000")] for ref in s["budget_references"]])
    p3 = load("p3", "summary")
    mini = sorted([r for r in p3["runs"] if r["kind"] == "minibatch"], key=lambda r:r["label"])
    out["P3TABLE"] = table(["Setting (one change)", "Final NLL", "Median $r$", "Usable probes"],
        [[escaped(r["label"].removeprefix("mini_")), f'{r["final_loss"]:.5f}',
          f'{r["median_stability_ratio"]:.3f}', f'{r["reliable"]}/{r["measured"]}'] for r in mini],
        size="small")
    out["SPECTRUMTABLE"] = table(["Tokens (M)", r"$\lambda_{\max}$", r"$\lambda_{\min}$", r"$\mathrm{tr}(H^2)/d$"],
        [[f'{d["tokens"]/1e6:.1f}', f'{d["lambda_max"]:.4f}', f'{d["lambda_min"]:.4f}',
          rf'${np.mean(d["hutchinson"]["squared_per_param"]):.3g}$']
         for d in [load("p4", f"a-adamw-{s}") for s in (0, 153, 1526, 9375)]])
    out["MANUALTABLE"] = table(["Scale $c$", "Global", "Head block", "Final norm block", "Val. NLL"],
        [[f'{g:g}', f'{d["lambda_max"]:.3f}', f'{d["tensors"]["lm_head.weight"]["lambda_max"]:.3f}',
          f'{d["tensors"]["model.norm.weight"]["lambda_max"]:.5f}', f'{d["validation_loss"]:.6f}']
         for g,d in [(g,load("p4", f"b-rescale-{g}")) for g in (.25,1,4,16)]])
    base = load("p4", "b-trained-coordinate_gain_1")["lambda_max"]
    trained_rows = []
    for g in (.25,1,4,16):
        tr = load("p4", f"coordinate_gain_{g}")
        p = ROOT / "p4" / f"b-trained-coordinate_gain_{g}.json"
        loss = tr["history"][-1]["val_loss"]
        if p.exists():
            d = load("p4", p.stem)
            ratio = d["lambda_max"] / base
            met = ratio >= 2 and 2.925 <= loss <= 2.931
            trained_rows.append([g,f"{loss:.6f}",f'{d["lambda_max"]:.3f}',f"{ratio:.2f}", "Yes" if met else "No"])
        else:
            trained_rows.append([g,f"{loss:.6f}","Pending","Pending","Unresolved"])
    out["TRAINEDTABLE"] = table(["Gain", "Final val. NLL", "Sharpness", r"Ratio to gain 1", "Strict target met?"], trained_rows)
    complete_gains = [r for r in trained_rows if r[-1] == "Yes"]
    missing_curvature = [r[0] for r in trained_rows if r[2] == "Pending"]
    out["TRAININGSTATUS"] = (
        "The strict target is met by gains " + ", ".join(str(r[0]) for r in complete_gains) +
        ": at least twice the gain-1 sharpness with validation inside [2.925, 2.931]."
        if complete_gains else
        "The strict training-time target is not established by the collected curvature measurements."
    )
    if missing_curvature:
        out["TRAININGSTATUS"] += (
            " Final Hessian probes remain pending for gains " +
            ", ".join(str(g) for g in missing_curvature) + "."
        )
    out["CURVATURECOUNT"] = str(sum((ROOT/"p4"/f"b-trained-coordinate_gain_{g}.json").exists() for g in (.25,1,4,16)))
    continuations = []
    for f in sorted((ROOT / "p4").glob("c-*.json")):
        d = json.loads(f.read_text())
        if "records" in d:
            continuations.append(d)
    out["CONTINUATIONCOUNT"] = str(len(continuations))
    if continuations:
        rows = []
        for d in continuations:
            vals = [v for v in d["records"] if "val_loss" in v]
            steps = [v for v in d["records"] if v["kind"] == "step"]
            rows.append([escaped(d["label"]), f'{vals[-1]["val_loss"]-vals[0]["val_loss"]:+.5f}',
                         f'{np.median([v["top_fraction"] for v in steps]):.3f}', len(steps)])
        out["SUBSPACERESULTS"] = table(["Arm", "Validation change", "Median top fraction", "Updates"], rows)
        out["SUBSPACEFIG"] = r"\fig{../results/p4/subspaces.pdf}{3.0in}{Collected continuation traces. Different basis settings are identified in the legend.}"
        out["SUBSPACESTATUS"] = f"{len(continuations)}/6 continuations have saved results. Incomplete comparisons remain unresolved."
        full = next((d for d in continuations if d["label"] == "c-full"), None)
        if full:
            vals = [v for v in full["records"] if "val_loss" in v]
            steps = [v for v in full["records"] if v["kind"] == "step"]
            probes = [v for v in full["records"] if v["kind"] == "refresh"]
            fraction = np.median([v["top_fraction"] for v in steps])
            pf = np.median([v["probe_gradient_fraction"] for v in probes])
            ratios = [v["lambda_max"]/v["heavy_ball_threshold"] for v in probes]
            out["SUBSPACESTATUS"] += (
                f' The full-update control lowers validation from {vals[0]["val_loss"]:.5f} to '
                f'{vals[-1]["val_loss"]:.5f}. Median top-10 energy is {fraction:.1%} of the minibatch '
                f'gradient and {pf:.1%} of the fresh probe gradient; measured curvature/threshold ratios '
                f'range from {min(ratios):.3f} to {max(ratios):.3f}. '
                'Thus the measured top-10 space does not contain most gradient energy in this control. '
                'This does not rule out concentration in a larger subspace or establish which projection learns faster.'
            ).replace("%", r"\%")
    else:
        out["SUBSPACERESULTS"] = r"\note{Empirical answer unavailable}{All six continuation jobs were pending at the remote status check. There are no recorded loss trajectories, gradient fractions, or speed comparisons to support a ranking. The graph below is the intervention design only.}"
        out["SUBSPACEFIG"] = r"\fig{figures/subspace_design.pdf}{2.0in}{Design diagram; no synthetic loss curves are substituted for missing measurements.}"
        out["SUBSPACESTATUS"] = "No continuation outcomes are available. Whether top-only or top-removed training improves this transformer remains unresolved."
    return out


def main():
    extra_figures()
    template = (HERE / "report_template.tex").read_text()
    for key, value in replacements().items():
        template = template.replace("<<" + key + ">>", value)
    if "<<" in template:
        raise ValueError("Unfilled template field")
    (HERE / "assignment3_report.tex").write_text(template)
    inputs = [p for part in ("p1","p2","p3","p4") for p in (ROOT/part).rglob("*")
              if p.is_file() and p.suffix in (".json", ".csv", ".pdf") and not p.name.endswith(".error.json")]
    provenance = {"generated_at": datetime.now().astimezone().isoformat(),
                  "assignment": "/Users/thomas/Downloads/a3_optimization2.pdf",
                  "inputs": {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(inputs)}}
    provenance["missing_p4_results"] = [
        j["label"] for j in json.loads((ROOT / "p34_jobs.json").read_text())
        if j["problem"] == "p4" and not (ROOT / "p4" / f'{j["label"]}.json').exists()
    ]
    assignment = Path(provenance["assignment"])
    if assignment.exists():
        provenance["assignment_sha256"] = hashlib.sha256(assignment.read_bytes()).hexdigest()
    (HERE / "sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for _ in range(2):
        result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "assignment3_report.tex"],
                                cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            print(result.stdout[-6000:])
            raise SystemExit(result.returncode)
    dest = ROOT / "assignment3_report.pdf"
    shutil.copyfile(HERE / "assignment3_report.pdf", dest)
    print(dest)


if __name__ == "__main__":
    main()
