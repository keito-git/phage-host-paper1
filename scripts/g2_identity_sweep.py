# MIT License. See LICENSE in repository root.
"""G2 - Sensitivity of the RBP-cluster split to the MMseqs2 identity threshold.

Reviewer R2 (comment 1) asked whether the conclusions hold when the clustering
threshold is lowered towards ~25% identity, i.e. when clusters become coarser
and the split therefore stricter.  This script re-runs the identical pipeline
(features, models, hyperparameters from ``f_benchmark_main.py``) at several
identity thresholds.

Predictions are tagged ``rbp_cluster_id{identity}`` so that nothing written by
``f_benchmark_main.py`` at the default threshold of 0.5 is overwritten.

Outputs
-------
``data/processed/splits/sweep_id{identity}_seed{seed}.parquet``
``data/processed/predictions/predictions_{method}_rbp_cluster_id{identity}_seed{seed}.parquet``
``reports/g2_identity_sweep_per_run.parquet`` / ``reports/g2_identity_sweep_summary.csv``
``reports/g2_identity_sweep_clusters.csv`` - cluster granularity per threshold
"""
from __future__ import annotations

from common import ensure_path

ensure_path()

import argparse
import json

import pandas as pd

import f_benchmark_main as F
from src.config import PROCESSED_DIR, REPORTS_DIR, ensure_dirs
from src.data.phlearn import flatten_loci, load_all, pair_with_first_rbp
from src.data.split import cluster_aware_split, leakage_report
from src.eval.aggregate import method_split_table, summarise_across_seeds
from src.utils.seed import set_global_seed

SPLITS_DIR = PROCESSED_DIR / "splits"


def main(identities: list[float], seeds: list[int]) -> None:
    ensure_dirs()
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    tables = load_all()
    pairs = pair_with_first_rbp(tables.interactions, tables.rbps)
    rbp_map = dict(zip(tables.rbps["phage_id"], tables.rbps["sequence"], strict=True))
    flat = flatten_loci(tables.loci)
    loci_concat = dict(zip(flat["host_id"], flat["k_locus_concat"], strict=True))
    phage_vec, host_vec = F._load_esm_phlearn()

    summary: dict = {"runs": [], "skipped": [], "clusters": []}
    tags: list[str] = []

    for identity in identities:
        tag = f"rbp_cluster_id{identity}"
        tags.append(tag)
        for seed in seeds:
            set_global_seed(seed)
            result = cluster_aware_split(
                pairs, sequence_col="rbp_sequence", id_col="phage_id",
                identity=identity, seed=seed,
            )
            split_df = pd.concat(
                [result.train.assign(split="train"),
                 result.val.assign(split="val"),
                 result.test.assign(split="test")],
                axis=0, ignore_index=True,
            )
            split_df.to_parquet(SPLITS_DIR / f"sweep_id{identity}_seed{seed}.parquet", index=False)

            sizes = result.clusters.groupby("cluster_id").size()
            leak = leakage_report(result, id_col="phage_id")
            test_df = split_df[split_df.split == "test"].reset_index(drop=True)
            rec = {
                "identity": identity, "seed": seed,
                "n_clusters": int(result.clusters.cluster_id.nunique()),
                "largest_cluster": int(sizes.max()),
                "median_cluster_size": float(sizes.median()),
                "n_train": int((split_df.split == "train").sum()),
                "n_test": int(len(test_df)),
                "n_test_pos": int((test_df.label == 1).sum()),
                "n_test_phages": int(test_df.phage_id.nunique()),
                "leakage_overlap": int(leak["train_val_overlap"] + leak["train_test_overlap"]
                                       + leak["val_test_overlap"]),
            }
            summary["clusters"].append(rec)
            print(json.dumps(rec), flush=True)

            if (test_df.label == 1).sum() < 2 or (test_df.label == 0).sum() < 2:
                summary["skipped"].append({**rec, "reason": "test_set_insufficient"})
                continue

            for name_, fn in (
                ("simple", lambda: F.run_simple_features(split_df, rbp_map, loci_concat, seed)),
                ("esm650", lambda: F.run_esm_concat(split_df, phage_vec, host_vec, seed)),
            ):
                try:
                    out = fn()
                except Exception as e:  # noqa: BLE001 - record and continue
                    summary["skipped"].append(
                        {"method": name_, "identity": identity, "seed": seed,
                         "reason": f"{type(e).__name__}: {e}"}
                    )
                    continue
                for method, sc in out.items():
                    F._save_preds(method, tag, seed, test_df, sc)
                    summary["runs"].append({"method": method, "identity": identity, "seed": seed})
                    print(f"  ok {method} id{identity} seed{seed}", flush=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary["clusters"]).to_csv(
        REPORTS_DIR / "g2_identity_sweep_clusters.csv", index=False)

    parts = []
    for p in sorted((PROCESSED_DIR / "predictions").glob("predictions_*.parquet")):
        d = pd.read_parquet(p)
        if not d.empty and d["split_kind"].iloc[0] in tags:
            parts.append(d)
    if parts:
        preds = pd.concat(parts, ignore_index=True)
        per_run = method_split_table(preds, n_bootstrap=1000)
        summ = summarise_across_seeds(per_run)
        per_run.to_parquet(REPORTS_DIR / "g2_identity_sweep_per_run.parquet", index=False)
        summ.to_csv(REPORTS_DIR / "g2_identity_sweep_summary.csv", index=False)
        print("\n==== IDENTITY SWEEP SUMMARY ====")
        print(summ.to_string(index=False))

    (REPORTS_DIR / "g2_identity_sweep_runlog.json").write_text(json.dumps(summary, indent=2))
    print(f"\nruns={len(summary['runs'])} skipped={len(summary['skipped'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities", type=float, nargs="*", default=[0.4, 0.3, 0.25])
    parser.add_argument("--seeds", type=int, nargs="*", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    main(args.identities, args.seeds)
