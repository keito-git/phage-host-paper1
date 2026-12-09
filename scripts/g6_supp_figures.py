"""Regenerate supplementary figures S1, S3 and S5.

The original generator for these figures was not kept in the repository, so
this script rebuilds them from the stored data. Three defects in the previous
versions are fixed here:

1. The panel labels (a) and (b) were drawn inside the axes and collided with
   the data. They are now placed above the axes.
2. In figure S3 the error bars were drawn over the in-bar annotations, hiding
   the sample counts. The annotations now sit to the right of the bar and of
   the error bar.
3. The inset of figure S1 reported 15 connected components. The phage-level
   split actually yields 20; the count is now computed, not written by hand.

Usage: python3 scripts/g6_supp_figures.py --outdir <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

REPORTS = ROOT / "reports"
SPLITS = ROOT / "data" / "processed" / "splits"
SEEDS = [42, 43, 44, 45, 46]

BLUE, ORANGE, RED, GREY = "#0072B2", "#E69F00", "#D55E00", "#666666"

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
}


def panel_label(ax, text: str) -> None:
    """Put a panel label above the axes so it cannot overlap the data."""
    ax.text(-0.02, 1.04, text, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, outdir: Path, stem: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", bbox_inches="tight",
                    dpi=400 if ext == "png" else None)
    plt.close(fig)
    print(f"wrote {outdir / stem}.pdf and .png")


def figure_s1(outdir: Path) -> None:
    from src.data.phlearn import load_all
    from src.data.phage_split import phage_level_split

    tables = load_all()
    split, _ = phage_level_split(tables.interactions, tables.rbps,
                                 identity=0.5, seed=SEEDS[0])
    sizes = split.clusters.groupby("cluster_id").size().sort_values(ascending=False)
    counts = []
    for seed in SEEDS:
        d = pd.read_parquet(SPLITS / f"phage_split_id0.5_seed{seed}.parquet")
        counts.append({"seed": seed,
                       "val": d[d.split == "val"].phage_id.nunique(),
                       "test": d[d.split == "test"].phage_id.nunique()})
    counts = pd.DataFrame(counts)

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7))

        ax = axes[0]
        ax.bar(np.arange(1, len(sizes) + 1), sizes.to_numpy(), color=BLUE,
               edgecolor="white", linewidth=0.4)
        ax.set_yscale("log")
        ax.set_xlabel("Component rank, largest first")
        ax.set_ylabel("Phages in component")
        n_single = int((sizes == 1).sum())
        ax.text(0.97, 0.95,
                f"Components: {len(sizes)}\nLargest: {sizes.max()}\n"
                f"Median: {sizes.median():.0f}\nSingletons: {n_single}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GREY, lw=0.6))
        panel_label(ax, "(a)")

        ax = axes[1]
        x = np.arange(len(counts))
        ax.bar(x - 0.19, counts["val"], 0.36, label="validation", color=ORANGE,
               edgecolor="white", linewidth=0.4)
        ax.bar(x + 0.19, counts["test"], 0.36, label="test", color=RED,
               edgecolor="white", linewidth=0.4)
        ax.set_xticks(x, [f"seed {s}" for s in counts.seed])
        ax.set_ylabel("Number of phages")
        ax.set_xlabel("Random seed")
        ax.legend(frameon=False, loc="upper left")
        ax.set_ylim(0, counts[["val", "test"]].to_numpy().max() * 1.28)
        panel_label(ax, "(b)")

        fig.tight_layout()
        save(fig, outdir, "figS1_components")
    print(f"  S1: components={len(sizes)} largest={sizes.max()} "
          f"median={sizes.median():.0f} singletons={n_single}")


def figure_s3(outdir: Path) -> None:
    d = pd.read_parquet(REPORTS / "f4_ktype_kaptive_2026-04-24.parquet")
    d = d[(d.method == "esm650_xgb") & (d.split_kind == "phage_component")
          & d.roc_auc.notna()]
    g = (d.groupby("k_type")
           .agg(n_seeds=("seed", "size"), n=("n", "sum"), n_pos=("n_pos", "sum"),
                mean=("roc_auc", "mean"), sd=("roc_auc", "std"))
           .sort_values("mean"))
    g["sd"] = g["sd"].fillna(0.0)

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(7.1, 0.26 * len(g) + 1.1))
        y = np.arange(len(g))
        colors = [RED if m < 0.5 else BLUE for m in g["mean"]]
        ax.barh(y, g["mean"], color=colors, height=0.66,
                edgecolor="white", linewidth=0.4)
        ax.errorbar(g["mean"], y, xerr=g["sd"], fmt="none", ecolor="black",
                    elinewidth=0.9, capsize=2.5, zorder=3)
        # Annotations go to the right of both the bar and its error bar.
        right = (g["mean"] + g["sd"]).to_numpy()
        for yi, (_, r), xr in zip(y, g.iterrows(), right):
            ax.text(xr + 0.015, yi,
                    f"n={int(r.n)}, pos={int(r.n_pos)}, seeds={int(r.n_seeds)}",
                    va="center", ha="left", fontsize=7, color="black")
        ax.axvline(0.5, color=GREY, ls="--", lw=0.9, label="chance")
        ax.set_yticks(y, g.index)
        ax.set_xlabel("ROC-AUC, mean across reporting seeds")
        ax.set_xlim(0, 1.42)
        ax.set_ylim(-0.7, len(g) - 0.3)
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        save(fig, outdir, "figS3_ktype")
    print(f"  S3: {len(g)} K-types, range {g['mean'].min():.2f}-{g['mean'].max():.2f}")


def figure_s5(outdir: Path) -> None:
    d = pd.read_parquet(REPORTS / "f10_per_run.parquet")
    d = d[d.split_kind == "phage_component"]
    head = "esm650_xgb"
    # The six benchmark methods only; the ESM-2 8M ablations belong to S2.
    others = ["esm650_logreg", "simple_xgb", "simple_logreg",
              "homology_1nn", "kmer_markov"]
    d = d[d.method.isin([head] + others)]
    piv = d.pivot_table(index="seed", columns="method", values="roc_auc")
    pal = dict(zip(others, [BLUE, ORANGE, "#009E73", RED, "#CC79A7"]))
    nice = lambda m: m.replace("_", "-")

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))
        x = np.arange(len(piv.index))

        ax = axes[0]
        ax.plot(x, piv[head], "D", ms=8, color="black", label=f"{nice(head)} (headline)")
        for m in others:
            ax.plot(x, piv[m], "o", ms=5, color=pal[m], label=nice(m), alpha=0.9)
        ax.axhline(0.5, color=GREY, ls="--", lw=0.9)
        ax.set_xticks(x, piv.index)
        ax.set_xlabel("Random seed")
        ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0.22, 0.80)
        panel_label(ax, "(a)")

        ax = axes[1]
        for m in others:
            ax.plot(x, piv[head] - piv[m], "o", ms=5, color=pal[m], label=nice(m), alpha=0.9)
        ax.axhline(0.0, color="black", lw=0.9)
        ax.set_xticks(x, piv.index)
        ax.set_xlabel("Random seed")
        ax.set_ylabel(f"$\\Delta$ ROC-AUC ({nice(head)} $-$ comparator)")
        panel_label(ax, "(b)")

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False,
                   bbox_to_anchor=(0.5, -0.08))
        fig.tight_layout()
        save(fig, outdir, "figS5_esm650_vs_comparators")
    print(f"  S5: {len(others) + 1} methods over {len(piv)} seeds")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "投稿用_CBC_2026-12-09" / "figures_supp"))
    a = ap.parse_args()
    out = Path(a.outdir)
    figure_s1(out)
    figure_s3(out)
    figure_s5(out)
