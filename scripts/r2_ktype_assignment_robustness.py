"""Reviewer request 3 (JBCB-1608): effect of K-locus assignment errors on the stratified analysis.

The K-locus of each host is assigned by an MMseqs2 search against the Kaptive reference proteins
and is therefore approximate. The reviewer asks what assignment errors would do to the
K-locus-stratified results. We answer by deliberately mis-assigning the hosts whose top-1 and
top-2 K-loci are closest in total bit score: for a margin threshold T, every host whose relative
bit-score margin falls below T is moved to its top-2 K-locus. We then repeat the stratified
evaluation and ask whether the per-K-locus ordering survives.

Usage: python3 code/scripts/r2_ktype_assignment_robustness.py
Writes: reports/revision_jbcb_2027/r2_ktype_assignment_robustness.{json,md}
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PRED = ROOT / "data" / "processed" / "predictions"
MARGIN = ROOT / "reports" / "table_s7_ktype_surrogate_bitscore_delta_2026-04-24.parquet"
OUT = ROOT / "reports" / "revision_jbcb_2027"

SEEDS = [42, 43, 44, 45, 46]
METHOD = "esm650_xgb"
SPLITS = ["phage_component", "rbp_cluster"]
THRESHOLDS = [20, 30, 50]  # relative bit-score margin (%) below which a host is re-assigned
MIN_POS = MIN_NEG = 2      # same reporting condition as the main text


def per_kl(split: str, mapping: dict[str, str]) -> pd.DataFrame:
    """Per-K-locus ROC-AUC/PR-AUC per seed, then averaged over seeds (main-text protocol)."""
    rows = []
    for seed in SEEDS:
        f = PRED / f"predictions_{METHOD}_{split}_seed{seed}.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f).copy()
        df["k_type"] = df["host_id"].map(mapping)
        for kl, sub in df.dropna(subset=["k_type"]).groupby("k_type"):
            y = sub["label"].to_numpy()
            if int((y == 1).sum()) < MIN_POS or int((y == 0).sum()) < MIN_NEG:
                continue
            rows.append(
                {
                    "seed": seed,
                    "k_type": kl,
                    "n": len(sub),
                    "n_pos": int((y == 1).sum()),
                    "roc_auc": float(roc_auc_score(y, sub["score"].to_numpy())),
                    "pr_auc": float(average_precision_score(y, sub["score"].to_numpy())),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["k_type", "n_seeds", "roc_mean", "pr_mean"])
    d = pd.DataFrame(rows)
    return (
        d.groupby("k_type")
        .agg(n_seeds=("seed", "nunique"), roc_mean=("roc_auc", "mean"), pr_mean=("pr_auc", "mean"))
        .reset_index()
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(MARGIN)
    base = dict(zip(m["host_id"], m["top1_kl"]))

    result: dict = {"n_hosts": int(len(m)), "variants": {}, "comparisons": []}
    for t in THRESHOLDS:
        amb = m[m["bits_delta_pct"] < t]
        result["variants"][f"margin_lt_{t}pct"] = {
            "n_reassigned": int(len(amb)),
            "frac_reassigned": float(len(amb) / len(m)),
        }

    for split in SPLITS:
        ref = per_kl(split, base).set_index("k_type")
        for t in THRESHOLDS:
            pert = dict(base)
            for _, r in m[m["bits_delta_pct"] < t].iterrows():
                pert[r["host_id"]] = r["top2_kl"]
            alt = per_kl(split, pert).set_index("k_type")

            shared = sorted(set(ref.index) & set(alt.index))
            if len(shared) >= 3:
                rho, p = spearmanr(ref.loc[shared, "roc_mean"], alt.loc[shared, "roc_mean"])
            else:
                rho, p = float("nan"), float("nan")
            delta = (alt.loc[shared, "roc_mean"] - ref.loc[shared, "roc_mean"]).abs()

            result["comparisons"].append(
                {
                    "split": split,
                    "threshold_pct": t,
                    "n_reassigned_hosts": int((m["bits_delta_pct"] < t).sum()),
                    "n_kl_reported_original": int(len(ref)),
                    "n_kl_reported_perturbed": int(len(alt)),
                    "n_kl_shared": len(shared),
                    "spearman_rho": float(rho),
                    "spearman_p": float(p),
                    "max_abs_delta_roc": float(delta.max()) if len(delta) else None,
                    "n_kl_delta_gt_0.10": int((delta > 0.10).sum()) if len(delta) else None,
                    "roc_range_original": [float(ref["roc_mean"].min()), float(ref["roc_mean"].max())],
                    "roc_range_perturbed": [float(alt["roc_mean"].min()), float(alt["roc_mean"].max())],
                }
            )

    (OUT / "r2_ktype_assignment_robustness.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = ["# Reviewer request 3: robustness of the K-locus-stratified analysis to assignment errors", ""]
    lines.append(f"Hosts: {result['n_hosts']}. Re-assigned to the top-2 K-locus when the relative")
    lines.append("bit-score margin falls below the threshold.")
    lines.append("")
    for t in THRESHOLDS:
        v = result["variants"][f"margin_lt_{t}pct"]
        lines.append(f"- margin < {t}%: {v['n_reassigned']} hosts ({v['frac_reassigned']*100:.1f}%) re-assigned")
    lines.append("")
    lines.append("| split | threshold | hosts moved | KLs | Spearman rho | p | max |dROC| | KLs with |dROC|>0.10 | ROC range (orig -> perturbed) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for c in result["comparisons"]:
        ro, rp = c["roc_range_original"], c["roc_range_perturbed"]
        lines.append(
            f"| {c['split']} | <{c['threshold_pct']}% | {c['n_reassigned_hosts']} | {c['n_kl_shared']} | "
            f"{c['spearman_rho']:.3f} | {c['spearman_p']:.3g} | {c['max_abs_delta_roc']:.3f} | "
            f"{c['n_kl_delta_gt_0.10']} | {ro[0]:.2f}-{ro[1]:.2f} -> {rp[0]:.2f}-{rp[1]:.2f} |"
        )
    (OUT / "r2_ktype_assignment_robustness.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
