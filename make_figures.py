"""Report/README figures from results/. Usage: python make_figures.py [results_dir] [out_dir]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK, QUIET, GRID, AXIS = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#9a9a9a"
GREY, BLUE, RED = "#b9b9b3", "#2a6fdb", "#c9423a"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": QUIET,
                     "xtick.color": QUIET, "ytick.color": QUIET, "font.family": "DejaVu Sans"})

GEN = [("G1", "qwen2.5-3b", "qwen2.5:3b"), ("G2", "llama3.2-3b", "llama3.2:3b"), ("G3", "gemma3-4b", "gemma3:4b"),
       ("G4", "llama3.2-1b", "llama3.2:1b"), ("G5", "qwen2.5-7b", "qwen2.5:7b")]
TASKS = [("ag_news", "AG News (40 real)"), ("sst2", "SST-2 (50 real)")]


def gain_by_generator():
    p = pd.read_csv(RES / "pgr_and_deltas.csv")
    p = p[(p.student == "distilbert") & (p.cond == "R+S")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, (task, title) in zip(axes, TASKS):
        for i, (slot, tag, name) in enumerate(GEN):
            r = p[(p.task == task) & (p.config_id == f"{task}__{slot}-{tag}__fewshot")]
            if r.empty:
                continue
            d, lo, hi = (r.iloc[0][c] * 100 for c in ("delta_acc_vs_R", "delta_ci_lo", "delta_ci_hi"))
            col = BLUE if lo > 0 else RED if hi < 0 else GREY
            ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round")
            ax.plot(d, i, "o", color=col, ms=8)
            ax.text(10.6, i, f"{d:+.1f}", va="center", color=QUIET, fontsize=9.5)
        ax.axvline(0, color=AXIS, lw=1.2)
        ax.set_xlim(-7, 10)
        ax.set_xticks([-5, 0, 5, 10])
        ax.grid(axis="x", color=GRID)
        ax.set_title(title, color=INK, fontsize=11, fontweight="bold")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(GEN)))
    axes[0].set_yticklabels([f"{s}  {n}" for s, _, n in GEN], color=INK)
    axes[0].invert_yaxis()
    fig.suptitle("Synthetic data helped on SST-2 for all five generators, on AG News for none",
                 x=0.02, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.02, 0.86, "Change in DistilBERT test accuracy from adding 500 synthetic items (points, 95% CI, 2 seeds). "
             "Blue: gain; red: loss; grey: no detectable change.", fontsize=9, color=QUIET)
    fig.tight_layout(rect=(0, 0, 0.97, 0.84))
    fig.savefig(OUT / "gain_by_generator.png", dpi=180)
    plt.close(fig)


def sst2_equivalence():
    s = pd.read_csv(RES / "summary.csv")
    s = s[(s.task == "sst2") & (s.student == "minilm")]
    real = s[s.config_id.isna()]
    k = {r.cond: r.acc_mean for r in real.itertuples()}
    pts = sorted([(int(c[7:]) * 2, a) for c, a in k.items() if c.startswith("curve_k")] + [(2000, k["R_ref"])])
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    syn = s[(s.cond == "R+S") & s.config_id.str.contains("__fewshot$", na=False)].acc_mean.values
    lo, hi = syn.min(), syn.max()

    def eq(a):
        j = int(np.argmax(ys >= a))
        return float(np.exp(np.log(xs[j - 1]) + (a - ys[j - 1]) / (ys[j] - ys[j - 1]) * (np.log(xs[j]) - np.log(xs[j - 1]))))

    elo, ehi = eq(lo), eq(hi)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhspan(lo, hi, color=BLUE, alpha=0.14, lw=0)
    ax.text(16.5, hi + 0.004, f"50 real + 500 synthetic, 5 generators: {lo:.3f} to {hi:.3f}", color=INK, fontsize=9.5)
    ax.plot(xs, ys, "-o", color=GREY, lw=2, ms=6)
    ax.plot(50, k["R"], "o", mfc="none", mec=INK, ms=8, mew=1.5)
    ax.text(44, k["R"] + 0.006, f"R: {k['R']:.3f}", ha="right", color=INK, fontsize=9.5)
    ax.text(xs[-1] * 0.93, ys[-1] + 0.006, f"2,000 real: {ys[-1]:.3f}", ha="right", color=QUIET, fontsize=9.5)
    for e, a, side in ((elo, lo, "right"), (ehi, hi, "left")):
        ax.plot([e, e], [0.585, a], color=BLUE, lw=1.2, ls=(0, (4, 4)))
        ax.text(e * (0.94 if side == "right" else 1.06), 0.59, f"~{round(e / 10) * 10:.0f}", ha=side, color=INK, fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000])
    ax.set_xticklabels(["20", "50", "100", "200", "500", "1,000", "2,000"])
    ax.set_xlim(15, 2600)
    ax.set_ylim(0.58, 0.84)
    ax.grid(axis="y", color=GRID)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("real labeled examples (log scale)")
    ax.set_ylabel("test accuracy (MiniLM + LR)")
    ax.set_title(f"On SST-2, 50 real + 500 synthetic matched about {round(elo / 10) * 10:.0f} to "
                 f"{round(ehi / 10) * 10:.0f} real labels", loc="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "sst2_real_label_equivalence.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    gain_by_generator()
    sst2_equivalence()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
