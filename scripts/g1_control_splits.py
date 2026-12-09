# MIT License. See LICENSE in repository root.
"""G1 - Control splits that vary ONLY the partitioning scheme.

Reviewer R1 (TCBB) asked for two runs whose only difference is whether
cluster-aware splitting is used.  This script adds three control splits that
reuse the exact pipeline, features, models and hyperparameters of
``f_benchmark_main.py``:

* ``random_pair``   - pairs shuffled at random (no grouping at all).
* ``phage_random``  - phages assigned at random (grouping by phage, but
  sequence-similarity boundaries ignored).
* ``klocus_group``  - whole host K-locus (KL) groups assigned together; this
  mirrors the leave-one-group-out setting of the original PhageHostLearn
  evaluation, which produced the headline ROC-AUC of 0.818.

Together with the existing ``rbp_cluster`` and ``phage_component`` splits this
gives a five-rung ladder from maximal to minimal leakage.

Outputs
-------
``data/processed/splits/control_{kind}_seed{seed}.parquet``
``data/processed/predictions/predictions_{method}_{kind}_seed{seed}.parquet``
``reports/g1_control_per_run.parquet`` / ``reports/g1_control_summary.csv``
"""
from __future__ import annotations

from common import ensure_path

ensure_path()

import argparse
import json

import numpy as np
import pandas as pd

import f_benchmark_main as F
from src.config import PROCESSED_DIR, REPORTS_DIR, ensure_dirs
from src.data.phlearn import flatten_loci, load_all, pair_with_first_rbp
from src.eval.aggregate import method_split_table, summarise_across_seeds
from src.utils.seed import set_global_seed

SPLITS_DIR = PROCESSED_DIR / "splits"
KTYPE_TSV = PROCESSED_DIR / "ktypes_kaptive.tsv"
VAL_SIZE, TEST_SIZE = 0.15, 0.15
CONTROL_KINDS = ("random_pair", "phage_random", "klocus_group")


def _assign(units: np.ndarray, seed: int) -> dict[str, str]:
    """Shuffle ``units`` and tag each one train / val / test (0.70/0.15/0.15)."""
    rng = np.random.default_rng(seed)
    units = np.array(sorted(units), dtype=object)
    rng.shuffle(units)
    n = len(units)
    n_test = max(1, int(round(n * TEST_SIZE)))
    n_val = max(1, int(round(n * VAL_SIZE)))
    tag = {}
    for i, u in enumerate(units):
        if i < n_test:
            tag[u] = "test"
        elif i < n_test + n_val:
            tag[u] = "val"
        else:
            tag[u] = "train"
    return tag


def build_control_split(kind: str, pairs: pd.DataFrame, seed: int) -> pd.DataFrame:
    df = pairs.copy()
    if kind == "random_pair":
        idx = np.arange(len(df))
        tag = _assign(idx.astype(object), seed)
        df["split"] = [tag[i] for i in idx]
        df["cluster_id"] = [f"pair{i}" for i in idx]          # one pair per unit
    elif kind == "phage_random":
        tag = _assign(df["phage_id"].unique(), seed)
        df["split"] = df["phage_id"].map(tag)
        df["cluster_id"] = df["phage_id"]                     # one phage per unit
    elif kind == "klocus_group":
        kt = pd.read_csv(KTYPE_TSV, sep="\t")[["host_id", "k_type"]]
        kmap = dict(zip(kt["host_id"], kt["k_type"], strict=True))
        # hosts without a Kaptive call form their own singleton group
        df["cluster_id"] = [kmap.get(h, f"UNASSIGNED_{h}") for h in df["host_id"]]
        tag = _assign(df["cluster_id"].unique(), seed)
        df["split"] = df["cluster_id"].map(tag)
    else:
        raise ValueError(f"unknown control kind: {kind}")
    if df["split"].isna().any():
        raise RuntimeError(f"{kind}: unassigned rows remain")
    return df


def main(seeds: list[int], kinds: list[str]) -> None:
    ensure_dirs()
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    tables = load_all()
    pairs = pair_with_first_rbp(tables.interactions, tables.rbps)
    rbp_map = dict(zip(tables.rbps["phage_id"], tables.rbps["sequence"], strict=True))
    flat = flatten_loci(tables.loci)
    loci_concat = dict(zip(flat["host_id"], flat["k_locus_concat"], strict=True))
    phage_vec, host_vec = F._load_esm_phlearn()

    summary: dict = {"runs": [], "skipped": [], "split_stats": []}

    for kind in kinds:
        for seed in seeds:
            set_global_seed(seed)
            split_df = build_control_split(kind, pairs, seed)
            split_df.to_parquet(SPLITS_DIR / f"control_{kind}_seed{seed}.parquet", index=False)

            test_df = split_df[split_df.split == "test"].reset_index(drop=True)
            stat = {
                "split_kind": kind, "seed": seed,
                "n_units": int(split_df["cluster_id"].nunique()),
                "n_train": int((split_df.split == "train").sum()),
                "n_test": int(len(test_df)),
                "n_test_pos": int((test_df.label == 1).sum()),
                "n_test_phages": int(test_df.phage_id.nunique()),
            }
            summary["split_stats"].append(stat)
            print(json.dumps(stat), flush=True)

            if (test_df.label == 1).sum() < 2 or (test_df.label == 0).sum() < 2:
                summary["skipped"].append({**stat, "reason": "test_set_insufficient"})
                continue

            for label, fn in (
                ("simple", lambda: F.run_simple_features(split_df, rbp_map, loci_concat, seed)),
                ("esm650", lambda: F.run_esm_concat(split_df, phage_vec, host_vec, seed)),
            ):
                try:
                    out = fn()
                except Exception as e:  # noqa: BLE001 - record and continue
                    summary["skipped"].append(
                        {"method": label, "split_kind": kind, "seed": seed,
                         "reason": f"{type(e).__name__}: {e}"}
                    )
                    continue
                for name, sc in out.items():
                    F._save_preds(name, kind, seed, test_df, sc)
                    summary["runs"].append({"method": name, "split_kind": kind, "seed": seed})
                    print(f"  ok {name} {kind} seed{seed}", flush=True)

    # ---- aggregate only the control runs -------------------------------
    parts = []
    for p in sorted((PROCESSED_DIR / "predictions").glob("predictions_*.parquet")):
        d = pd.read_parquet(p)
        if not d.empty and d["split_kind"].iloc[0] in CONTROL_KINDS:
            parts.append(d)
    if parts:
        preds = pd.concat(parts, ignore_index=True)
        per_run = method_split_table(preds, n_bootstrap=1000)
        summ = summarise_across_seeds(per_run)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        per_run.to_parquet(REPORTS_DIR / "g1_control_per_run.parquet", index=False)
        summ.to_csv(REPORTS_DIR / "g1_control_summary.csv", index=False)
        print("\n==== CONTROL SUMMARY ====")
        print(summ.to_string(index=False))

    (REPORTS_DIR / "g1_control_runlog.json").write_text(json.dumps(summary, indent=2))
    print(f"\nruns={len(summary['runs'])} skipped={len(summary['skipped'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="*", default=[42, 43, 44, 45, 46])
    parser.add_argument("--kinds", type=str, nargs="*", default=list(CONTROL_KINDS))
    args = parser.parse_args()
    main(args.seeds, args.kinds)
