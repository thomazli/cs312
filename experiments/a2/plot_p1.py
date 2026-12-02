"""Plot supplied P1 sweeps offline; record P1a predictions before loading P1b.

Run without flags for P1a, then add --include-p1b to reveal the comparison.
Outputs are PNG/PDF figures, a CSV summary, and a source-only prediction JSON.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "a2-matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from experiments.a2.provided_sweeps import load

OUTPUT = Path(__file__).resolve().parent / "plots" / "p1"
TARGETS = (1_228_800_000, 1_843_200_000, 2_457_600_000)
REFERENCE_TOKENS = 153_600_000
REFERENCE_LR = .003
BLUE, ORANGE = "#2463a6", "#c65d21"


def budget_label(tokens):
    return f"{tokens / 1e9:g}B" if tokens >= 1e9 else f"{tokens / 1e6:g}M"


def fit_sweeps(rows):
    fits = []
    for tokens in sorted({row["tokens"] for row in rows}):
        group = sorted((r for r in rows if r["tokens"] == tokens),
                       key=lambda r: r["learning_rate"])
        lrs = np.array([r["learning_rate"] for r in group])
        losses = np.array([r["final_val_loss"] for r in group])
        if len(lrs) < 3 or len(set(lrs)) != len(lrs):
            raise ValueError(f"Expected at least three distinct LRs at {tokens} tokens")
        # Centering keeps the quadratic well conditioned; logs are natural logs.
        coefficients = np.polyfit(np.log(lrs / REFERENCE_LR), losses, 2)
        curvature, slope, _ = coefficients
        if curvature <= 0 or not np.all(np.isfinite(coefficients)):
            raise ValueError(f"No finite convex quadratic at {tokens} tokens")
        optimum = float(REFERENCE_LR * np.exp(-slope / (2 * curvature)))
        if not lrs.min() <= optimum <= lrs.max():
            raise ValueError(f"Fitted optimum outside measured grid at {tokens} tokens")
        fits.append(dict(tokens=tokens, lrs=lrs, losses=losses,
                         coefficients=coefficients, optimum=optimum))
    return fits


def fitted_loss(fit, lr):
    return np.polyval(fit["coefficients"], np.log(np.asarray(lr) / REFERENCE_LR))


def predict(law, tokens):
    return law["reference_lr"] * (np.asarray(tokens) / REFERENCE_TOKENS) ** law["exponent"]


def source_predictions(fits, output):
    x = np.log([f["tokens"] / REFERENCE_TOKENS for f in fits])
    y = np.log([f["optimum"] for f in fits])
    exponent, intercept = np.polyfit(x, y, 1)
    law = {"reference_tokens": REFERENCE_TOKENS,
           "reference_lr": float(np.exp(intercept)), "exponent": float(exponent)}
    record = {
        "method": "Quadratic loss in ln(LR / .003); power law fit to P1a optima only",
        "source_optima": [{"tokens": f["tokens"], "lr": f["optimum"]} for f in fits],
        "power_law": law,
        "p1b_predictions": [{"tokens": t, "lr": float(predict(law, t))} for t in TARGETS],
    }
    path = output / "p1a_predictions.json"
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"Source fit changed; use a new --output directory to preserve {path}")
    else:
        path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"P1a-only law: LR = {law['reference_lr']:.7f} * (D / 153.6M)^{exponent:.4f}")
    for row in record["p1b_predictions"]:
        print(f"Prediction at {budget_label(row['tokens'])}: {row['lr']:.7f}")
    return law


def save(fig, output, name):
    for extension in ("png", "pdf"):
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
        print(path)
    plt.close(fig)


def plot_sweeps(source, targets, law, output):
    nrows = 2 if targets else 1
    fig, axes = plt.subplots(nrows, 3, figsize=(13, 4 * nrows + .4), squeeze=False)
    for i, fit in enumerate(source + targets):
        ax = axes.flat[i]
        is_target = i >= len(source)
        color = ORANGE if is_target else BLUE
        grid = np.geomspace(fit["lrs"].min(), fit["lrs"].max(), 200)
        ax.plot(grid, fitted_loss(fit, grid), color=color, label="Quadratic fit")
        ax.scatter(fit["lrs"], fit["losses"], color=color, s=45, zorder=4,
                   label="Measured final loss")
        ax.scatter([fit["optimum"]], [fitted_loss(fit, fit["optimum"])],
                   marker="*", s=140, color=color, edgecolor="white", zorder=5,
                   label="Fitted optimum")
        for lr, loss in zip(fit["lrs"], fit["losses"]):
            ax.annotate(f"{loss:.4f}", (lr, loss), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8)
        if is_target:
            ax.axvline(float(predict(law, fit["tokens"])), color=BLUE, ls="--",
                       label="P1a LR prediction")
        ax.set_xscale("log")
        ax.set_xticks(fit["lrs"], [f"{lr:g}" for lr in fit["lrs"]])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Peak learning rate (log scale)")
        ax.set_ylabel("Final validation loss")
        part = "P1b" if is_target else "P1a"
        ax.set_title(f"{part} · {budget_label(fit['tokens'])} tokens\n"
                     f"Fitted optimal LR = {fit['optimum']:.5f}")
        ax.margins(y=.25)
        if i in (0, 3):
            ax.legend(fontsize=8, loc="best")
    fig.suptitle("Learning-rate sweeps: measured losses and local fits", fontsize=16)
    fig.text(.5, .01, "Each panel has its own loss scale. Three points determine each quadratic; "
             "stars are estimates, not additional runs.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    save(fig, output, "p1ab_sweeps" if targets else "p1a_sweeps")


def plot_scaling(source, targets, law, output):
    fits = source + targets
    fig, (ax, loss_ax) = plt.subplots(1, 2, figsize=(13, 5))
    source_grid = np.geomspace(source[0]["tokens"], source[-1]["tokens"], 100)
    future_grid = np.geomspace(source[-1]["tokens"], TARGETS[-1], 100)
    ax.plot(source_grid / 1e9, predict(law, source_grid), color=BLUE, label="P1a power-law fit")
    ax.plot(future_grid / 1e9, predict(law, future_grid), color=BLUE, ls="--",
            label="Extrapolation from P1a")
    ax.scatter([f["tokens"] / 1e9 for f in source], [f["optimum"] for f in source],
               color=BLUE, s=65, zorder=4, label="P1a fitted optima")
    ax.scatter(np.array(TARGETS) / 1e9, predict(law, TARGETS), marker="D",
               facecolors="white", edgecolors=BLUE, s=65, zorder=4, label="P1b predicted optima")
    if targets:
        ax.scatter([f["tokens"] / 1e9 for f in targets], [f["optimum"] for f in targets],
                   color=ORANGE, s=65, zorder=5, label="P1b fitted optima")
        for fit in targets:
            ax.plot([fit["tokens"] / 1e9] * 2,
                    [fit["optimum"], float(predict(law, fit["tokens"]))],
                    color=ORANGE, alpha=.5)
    ax.set(xscale="log", yscale="log", xlabel="Training tokens (billions, log scale)",
           ylabel="Optimal peak LR (log scale)", title="Does the small-budget trend continue?")
    ax.set_yticks([.002, .003, .004, .005], [".002", ".003", ".004", ".005"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=8)
    ax.text(.03, .03, f"P1a fit: η* = {law['reference_lr']:.5f} × (D / 153.6M)"
            f"$^{{{law['exponent']:.3f}}}$", transform=ax.transAxes, fontsize=10)
    for lr, color in zip(source[0]["lrs"], ("#27836c", "#7055a1", "#ba7520")):
        losses = [float(f["losses"][np.flatnonzero(f["lrs"] == lr)[0]]) for f in fits]
        loss_ax.plot([f["tokens"] / 1e9 for f in fits], losses, "o-", color=color,
                     label=f"Measured, LR = {lr:g}")
    loss_ax.set(xscale="log", xlabel="Training tokens (billions, log scale)",
                ylabel="Final validation loss", title="More data lowers loss across the LR grid")
    loss_ax.legend(fontsize=9)
    all_budgets = [f["tokens"] for f in source] + list(TARGETS)
    for panel in (ax, loss_ax):
        budgets = all_budgets if panel is ax else [f["tokens"] for f in fits]
        panel.set_xticks(np.array(budgets) / 1e9, [f"{t / 1e9:g}" for t in budgets], rotation=25)
        panel.xaxis.set_minor_formatter(NullFormatter())
    fig.suptitle("P1a → P1b: predict first, then compare" if targets else
                 "P1a: source fit and predictions for larger budgets", fontsize=16)
    fig.text(.5, .01, "AdamW · weight decay 0.1 · linear decay · batch 64 · seed 42. "
             "No uncertainty intervals: one supplied run per configuration.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    save(fig, output, "p1ab_scaling" if targets else "p1a_scaling")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-p1b", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": .18, "axes.titlepad": 12})
    source = fit_sweeps(load("P1a"))
    law = source_predictions(source, args.output)  # Persist before accessing P1b.
    targets = fit_sweeps(load("P1b")) if args.include_p1b else []
    plot_sweeps(source, targets, law, args.output)
    plot_scaling(source, targets, law, args.output)
    name = "p1ab_summary.csv" if targets else "p1a_summary.csv"
    with (args.output / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["part", "tokens", "fitted_optimal_lr",
            "fitted_min_loss", "best_sampled_lr", "best_sampled_loss",
            "p1a_law_lr", "lr_prediction_error_percent"])
        writer.writeheader()
        for fit in source + targets:
            best = int(np.argmin(fit["losses"]))
            predicted = float(predict(law, fit["tokens"]))
            writer.writerow(dict(part="P1a" if fit["tokens"] <= source[-1]["tokens"] else "P1b",
                tokens=fit["tokens"], fitted_optimal_lr=fit["optimum"],
                fitted_min_loss=float(fitted_loss(fit, fit["optimum"])),
                best_sampled_lr=fit["lrs"][best], best_sampled_loss=fit["losses"][best],
                p1a_law_lr=predicted,
                lr_prediction_error_percent=100 * (predicted / fit["optimum"] - 1)))


if __name__ == "__main__":
    main()
