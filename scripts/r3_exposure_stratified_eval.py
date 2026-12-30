"""Reviewer request 1 (JBCB-1608): is the reported accuracy explained by pretraining exposure?

Reads the per-query maximum identity to UniRef50 produced by
r3_pretraining_exposure_search.sh, attaches it to each phage, and stratifies the stored
per-pair predictions by that identity. Two questions are asked.

(a) Within a split, are phages close to the pretraining corpus predicted better than phages far
    from it? If exposure inflated our numbers, the far bin would be much worse.
(b) Does the exposure profile differ across the five partitioning schemes? It cannot, because
    exposure is a fixed property of each sequence, but we verify it rather than assert it.

Usage: python3 code/scripts/r3_exposure_stratified_eval.py
Writes: reports/revision_jbcb_2027/r3_exposure_stratified.{json,md}
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PRED = ROOT / "data" / "processed" / "predictions"
OUT = ROOT / "reports" / "revision_jbcb_2027"

SEEDS = [42, 43, 44, 45, 46]
METHODS = ["esm650_xgb", "simple_xgb"]
SPLITS = ["random_pair", "phage_random", "klocus_group", "phage_component", "rbp_cluster"]
# The twilight zone of sequence similarity sits below about 30% identity.
BINS = [0, 30, 50, 70, 90, 100.01]
LABELS = ["<30", "30-50", "50-70", "70-90", ">=90"]


def phage_identity() -> pd.DataFrame:
    """Maximum identity to UniRef50 per phage, taken over that phage's RBPs."""
    f = OUT / "rbp_max_identity.tsv"
    if not f.exists():
        raise SystemExit(f"missing {f}; run r3_pretraining_exposure_search.sh first")
    d = pd.read_csv(f, sep="\t")
    # RBP ids are of the form "<phage>::<protein>".
    d["phage_id"] = d["query"].str.split("::").str[0]
    return (
        d.groupby("phage_id")
        .agg(max_pident=("max_pident", "max"), mean_pident=("max_pident", "mean"),
             n_rbp=("query", "size"))
        .reset_index()
    )


def metrics(y, s) -> dict:
    if len(set(y)) < 2:
        return {"roc_auc": None, "pr_auc": None}
    return {"roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ident = phage_identity()
    ident["bin"] = pd.cut(ident["max_pident"], bins=BINS, labels=LABELS, include_lowest=True)

    result: dict = {
        "n_phages_with_identity": int(len(ident)),
        "identity_summary": {
            "median_max_pident": float(ident["max_pident"].median()),
            "min": float(ident["max_pident"].min()),
            "max": float(ident["max_pident"].max()),
            "bin_counts": {k: int(v) for k, v in ident["bin"].value_counts().items()},
        },
        "stratified": [],
    }

    mapping = dict(zip(ident["phage_id"], ident["bin"].astype(str)))
    for method in METHODS:
        for split in SPLITS:
            frames = []
            for seed in SEEDS:
                f = PRED / f"predictions_{method}_{split}_seed{seed}.parquet"
                if f.exists():
                    frames.append(pd.read_parquet(f))
            if not frames:
                continue
            df = pd.concat(frames, ignore_index=True)
            df["bin"] = df["phage_id"].map(mapping)
            n_unmapped = int(df["bin"].isna().sum())
            for b in LABELS:
                sub = df[df["bin"] == b]
                if sub.empty:
                    continue
                m = metrics(sub["label"].to_numpy(), sub["score"].to_numpy())
                result["stratified"].append(
                    {
                        "method": method, "split": split, "bin": b,
                        "n_pairs": int(len(sub)),
                        "n_phages": int(sub["phage_id"].nunique()),
                        "n_pos": int((sub["label"] == 1).sum()),
                        **m,
                    }
                )
            result.setdefault("unmapped_pairs", {})[f"{method}|{split}"] = n_unmapped

    (OUT / "r3_exposure_stratified.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Reviewer request 1: performance stratified by identity to the pretraining corpus", "",
             f"Phages with an identity estimate: {result['n_phages_with_identity']}.",
             f"Median maximum identity to UniRef50: "
             f"{result['identity_summary']['median_max_pident']:.1f}%.",
             f"Phages per bin: {result['identity_summary']['bin_counts']}", "",
             "| method | split | identity bin | pairs | phages | positives | ROC-AUC | PR-AUC |",
             "|---|---|---|---|---|---|---|---|"]
    for r in result["stratified"]:
        roc = f"{r['roc_auc']:.3f}" if r["roc_auc"] is not None else "--"
        pr = f"{r['pr_auc']:.3f}" if r["pr_auc"] is not None else "--"
        lines.append(f"| {r['method'].replace('_','-')} | {r['split']} | {r['bin']} | {r['n_pairs']} "
                     f"| {r['n_phages']} | {r['n_pos']} | {roc} | {pr} |")
    (OUT / "r3_exposure_stratified.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
