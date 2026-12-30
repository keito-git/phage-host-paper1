"""Reviewer request 1, part 3: does potential pretraining exposure explain our results?

r3_uniparc_dates.py establishes which receptor-binding proteins could have been in the ESM-2
pretraining corpus at all. Here we split the stored per-pair predictions by whether a phage
carries any such protein and compare performance. If exposure drove the reported accuracy, the
possibly-exposed group would be consistently better across every partitioning scheme.

Usage: python3 -I code/scripts/r3_exposure_stratified_uniparc.py
Writes: reports/revision_jbcb_2027/r3_exposure_stratified_uniparc.{json,md}
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PRED = ROOT / "data" / "processed" / "predictions"
OUT = ROOT / "reports" / "revision_jbcb_2027"
SRC = OUT / "r3_uniparc_exposure_rbp_dated.json"

SEEDS = [42, 43, 44, 45, 46]
METHODS = ["esm650_xgb", "simple_xgb"]
SPLITS = ["random_pair", "phage_random", "klocus_group", "phage_component", "rbp_cluster"]
# Conservative: an unknown entry date is treated as possibly exposed.
EXPOSED = {"present_before_cutoff", "present_date_unknown"}


def main() -> None:
    d = json.load(io.open(SRC, encoding="utf-8"))
    exp_rbp = [r["id"] for r in d["records"] if r["exposure"] in EXPOSED]
    exp_phages = {r.split("::")[0] for r in exp_rbp}
    all_phages = {r["id"].split("::")[0] for r in d["records"]}

    result = {
        "cutoff": d["cutoff"],
        "n_rbp_total": d["n_sequences"],
        "n_rbp_possibly_exposed": len(exp_rbp),
        "n_phages_total": len(all_phages),
        "n_phages_possibly_exposed": len(exp_phages),
        "phages_possibly_exposed": sorted(exp_phages),
        "exposure_counts": d["counts"],
        "stratified": [],
    }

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
            df["exposed"] = df["phage_id"].isin(exp_phages)
            row = {"method": method, "split": split}
            for flag, key in [(True, "exposed"), (False, "unexposed")]:
                s = df[df["exposed"] == flag]
                if len(s) and s["label"].nunique() > 1:
                    row[key] = {
                        "n_pairs": int(len(s)),
                        "n_pos": int(s["label"].sum()),
                        "n_phages": int(s["phage_id"].nunique()),
                        "roc_auc": float(roc_auc_score(s["label"], s["score"])),
                        "pr_auc": float(average_precision_score(s["label"], s["score"])),
                    }
                else:
                    row[key] = {"n_pairs": int(len(s)), "roc_auc": None, "pr_auc": None}
            result["stratified"].append(row)

    (OUT / "r3_exposure_stratified_uniparc.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Performance split by potential ESM-2 pretraining exposure", "",
             f"At most {result['n_rbp_possibly_exposed']} of {result['n_rbp_total']} "
             f"receptor-binding proteins could have been in the corpus, carried by "
             f"{result['n_phages_possibly_exposed']} of {result['n_phages_total']} phages.", "",
             "| method | split | ROC-AUC (possibly exposed) | ROC-AUC (not exposed) | pairs (exp/unexp) |",
             "|---|---|---|---|---|"]
    for r in result["stratified"]:
        e, u = r["exposed"], r["unexposed"]
        fe = f"{e['roc_auc']:.3f}" if e["roc_auc"] is not None else "--"
        fu = f"{u['roc_auc']:.3f}" if u["roc_auc"] is not None else "--"
        lines.append(f"| {r['method'].replace('_','-')} | {r['split']} | {fe} | {fu} | "
                     f"{e['n_pairs']}/{u['n_pairs']} |")
    (OUT / "r3_exposure_stratified_uniparc.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
