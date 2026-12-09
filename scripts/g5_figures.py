# MIT License. See LICENSE in repository root.
"""G5 - Split-ladder figure for the paper and the graphical abstract.

Every value is read from the stored result tables; nothing is hard-coded.
"""
from __future__ import annotations

from common import ensure_path

ensure_path()

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, REPORTS_DIR

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# lenient -> strict
LADDER = [
    ("random_pair", "Random\npair"),
    ("phage_random", "Random\nphage"),
    ("klocus_group", "Host\nK-locus"),
    ("phage_component", "Phage\nlevel"),
    ("rbp_cluster", "RBP\ncluster"),
]
METHODS = [("esm650_xgb", "esm650-xgb", "#0072B2", "o"),
           ("simple_xgb", "simple-xgb", "#D55E00", "s")]
UPSTREAM_HEADLINE, UPSTREAM_LOWER = 0.818, 0.657


def load() -> pd.DataFrame:
    a = pd.read_parquet(REPORTS_DIR / "f10_summary.parquet")
    b = pd.read_csv(REPORTS_DIR / "g1_control_summary.csv")
    d = pd.concat([a, b], ignore_index=True)
    keep = [k for k, _ in LADDER]
    d = d[d.split_kind.isin(keep) & d.method.isin([m for m, *_ in METHODS])]
    return d.set_index(["method", "split_kind"])


def prevalence() -> float:
    s = pd.read_parquet(PROCESSED_DIR / "splits" / "split_id0.5_seed42.parquet")
    return float(s.label.mean())


def series(d: pd.DataFrame, method: str, col: str):
    mean = [d.loc[(method, k), f"{col}_mean"] for k, _ in LADDER]
    std = [d.loc[(method, k), f"{col}_std"] for k, _ in LADDER]
    return np.array(mean, dtype=float), np.array(std, dtype=float)


def paper_figure(d: pd.DataFrame, prev: float, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    x = np.arange(len(LADDER))
    for ax, col, label in zip(axes, ("roc_auc", "pr_auc"), ("ROC-AUC", "PR-AUC")):
        for method, name, colour, marker in METHODS:
            m, s = series(d, method, col)
            ax.errorbar(x, m, yerr=s, marker=marker, color=colour, label=name,
                        lw=1.4, ms=5, capsize=2.5, elinewidth=0.9, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in LADDER], fontsize=8)
        ax.set_ylabel(label, fontsize=10)
        ax.tick_params(labelsize=8.5)
        ax.grid(axis="y", lw=0.4, alpha=0.35, zorder=0)
    # Reference lines are named in the legend. Inline labels cannot be placed
    # anywhere on these axes without crossing a series or an error bar.
    axes[0].axhline(UPSTREAM_HEADLINE, ls="--", lw=0.9, color="#555555",
                    zorder=1, label=f"{UPSTREAM_HEADLINE:.3f} upstream")
    axes[0].axhline(UPSTREAM_LOWER, ls=":", lw=0.9, color="#555555",
                    zorder=1, label=f"{UPSTREAM_LOWER:.3f} upstream")
    axes[0].axhline(0.5, ls="-", lw=0.7, color="#999999", zorder=1,
                    label="chance")
    axes[1].axhline(prev, ls="-", lw=0.7, color="#999999", zorder=1,
                    label=f"positive rate {prev:.3f}")
    axes[0].set_ylim(0.26, 0.96)
    axes[1].set_ylim(-0.04, 0.70)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left",
                   handlelength=2.2, labelspacing=0.3)
    axes[1].legend(fontsize=7.5, frameon=False, loc="upper right",
                   handlelength=2.2)
    for ax, tag in zip(axes, ("(a)", "(b)")):
        ax.set_title(tag, fontsize=10, loc="left")
    fig.supxlabel("Partitioning scheme, from most lenient to most stringent",
                  fontsize=9, y=0.015)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out, "and", out.with_suffix(".png"))


def graphical_abstract(d: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    x = np.arange(len(LADDER))
    m, s = series(d, "esm650_xgb", "roc_auc")
    ax.axhspan(UPSTREAM_LOWER, UPSTREAM_HEADLINE, color="#CCCCCC", alpha=0.45, zorder=0)
    ax.text(4.4, (UPSTREAM_LOWER + UPSTREAM_HEADLINE) / 2,
            "range reported\nupstream", fontsize=8, color="#444444",
            va="center", ha="right")
    ax.errorbar(x, m, yerr=s, marker="o", color="#0072B2", lw=1.8, ms=6,
                capsize=3, elinewidth=1.0, zorder=3)
    ax.axhline(0.5, ls="-", lw=0.7, color="#999999", zorder=1)
    ax.text(0.05, 0.5, "chance", fontsize=8, color="#999999", va="bottom")
    ax.annotate(f"{m[0]:.3f}", (x[0], m[0]), textcoords="offset points",
                xytext=(6, 6), fontsize=9, color="#0072B2")
    ax.annotate(f"{m[-1]:.3f}", (x[-1], m[-1]), textcoords="offset points",
                xytext=(-46, -4), fontsize=9, color="#0072B2")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in LADDER], fontsize=9)
    ax.set_ylabel("ROC-AUC", fontsize=11)
    ax.set_ylim(0.45, 0.95)
    ax.tick_params(labelsize=9)
    ax.grid(axis="y", lw=0.4, alpha=0.35, zorder=0)
    ax.set_title("Only the data split changes; the model does not",
                 fontsize=11, pad=8)
    ax.set_xlabel("Grouping becomes stricter", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    from PIL import Image
    w, h = Image.open(png).size
    print(f"wrote {out} and {png} ({w}x{h} px, "
          f"{'OK' if w >= 1328 else 'TOO NARROW for CBC'})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()
    d, prev = load(), prevalence()
    (args.outdir / "figures").mkdir(parents=True, exist_ok=True)
    paper_figure(d, prev, args.outdir / "figures" / "fig_split_ladder.pdf")
    graphical_abstract(d, args.outdir / "graphical_abstract.pdf")
