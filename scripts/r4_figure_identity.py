"""Supplementary figure for the second JBCB revision: similarity to the ESM-2 pretraining
corpus, and accuracy stratified by that similarity.

Panel (a) answers the editor's first request: the distribution of sequence identity between
our proteins and UniRef50 2021_04, the release ESM-2 was pretrained on.
Panel (b) answers the second: ROC-AUC within identity bands, with the pretraining-free
baseline drawn alongside the ESM-2 model. If pretraining exposure produced our numbers, the
gap between the two should widen as identity rises.

Usage: python3 -I code/scripts/r4_figure_identity.py [--outdir <dir>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports" / "revision_jbcb_2027"

# Okabe-Ito: safe for the common forms of colour vision deficiency.
BLUE, ORANGE, GREY, GREEN = "#0072B2", "#E69F00", "#666666", "#009E73"

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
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

# The two splits where the editor's concern bites hardest: both are cluster-aware, so any
# remaining signal cannot come from near-duplicate pairs inside our own data.
FOCUS_SPLITS = ["klocus_group", "rbp_cluster"]
PRETRAINED = "esm650_xgb"
CONTROL = "simple_xgb"


def panel_label(ax, text: str) -> None:
    ax.text(-0.02, 1.04, text, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")


def panel_a(ax, per_protein: pd.DataFrame) -> None:
    """Empirical cumulative distribution of maximum identity to the corpus."""
    for kind, colour, label in [("rbp", BLUE, "Phage receptor-binding proteins"),
                                ("host", ORANGE, "Host K-locus proteins")]:
        v = np.sort(per_protein.loc[per_protein["kind"] == kind, "identity_pct"].to_numpy())
        if v.size == 0:
            continue
        y = np.arange(1, v.size + 1) / v.size
        ax.step(v, y, where="post", color=colour, lw=1.4,
                label=f"{label} (n={v.size})")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Maximum sequence identity to UniRef50 2021_04 (%)")
    ax.set_ylabel("Cumulative fraction of proteins")
    ax.axvline(50, color=GREY, lw=0.7, ls=":")
    ax.legend(loc="upper left", frameon=False)


def panel_b(ax, stratified: pd.DataFrame) -> None:
    """ROC-AUC per identity band, ESM-2 against the pretraining-free control.

    Only bands for which a ROC-AUC exists are drawn. The lowest bands hold at most a single
    phage, which gives no ROC-AUC, so plotting them would leave the panel part empty.
    """
    all_bands = ["<30%", "30-50%", "50-70%", "70-90%", ">=90%"]
    populated = stratified[(stratified["side"] == "phage") &
                           (stratified["split"].isin(FOCUS_SPLITS)) &
                           (stratified["roc_auc"].notna())]["band"].unique()
    bands = [b for b in all_bands if b in set(populated)]
    x = np.arange(len(bands))
    styles = {("klocus_group", PRETRAINED): (BLUE, "-", "o"),
              ("klocus_group", CONTROL): (BLUE, "--", "s"),
              ("rbp_cluster", PRETRAINED): (ORANGE, "-", "o"),
              ("rbp_cluster", CONTROL): (ORANGE, "--", "s")}
    for split in FOCUS_SPLITS:
        for method in [PRETRAINED, CONTROL]:
            colour, ls, marker = styles[(split, method)]
            y, keep = [], []
            for i, b in enumerate(bands):
                r = stratified[(stratified["split"] == split) &
                               (stratified["method"] == method) &
                               (stratified["side"] == "phage") &
                               (stratified["band"] == b)]
                if r.empty or pd.isna(r.iloc[0]["roc_auc"]):
                    continue
                y.append(float(r.iloc[0]["roc_auc"]))
                keep.append(i)
            if not y:
                continue
            tag = "ESM-2" if method == PRETRAINED else "no pretraining"
            ax.plot(np.asarray(keep), y, color=colour, ls=ls, marker=marker,
                    ms=3.5, lw=1.3, label=f"{split} / {tag}")
    ax.axhline(0.5, color=GREY, lw=0.7, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(bands)
    ax.set_xlabel("Maximum identity of the phage's proteins to UniRef50 2021_04")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.3, 1.0)
    ax.legend(loc="upper left", frameon=False, ncol=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "投稿用_JBCB_2026-12-23" / "figures"))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    per_protein = pd.read_csv(REPORTS / "r4_identity_per_protein.csv")
    stratified = pd.DataFrame(
        json.loads((REPORTS / "r4_identity_stratified.json").read_text(encoding="utf-8"))
        ["stratified"])

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
        panel_a(axes[0], per_protein)
        panel_b(axes[1], stratified)
        panel_label(axes[0], "(a)")
        panel_label(axes[1], "(b)")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(outdir / f"fig_pretraining_identity.{ext}",
                        bbox_inches="tight", dpi=400 if ext == "png" else None)
        plt.close(fig)
    print(f"written: {outdir / 'fig_pretraining_identity.pdf'}")


if __name__ == "__main__":
    main()
