# MIT License. See LICENSE in repository root.
"""G4 - Is the residual predictive power genuine, and is the KL heterogeneity real?

Addresses reviewer R2 comments 3 and 4.

Part A (R2-4).  Under the cluster-aware splits the PR-AUC is small in absolute
terms but exceeds the positive rate.  We test the null hypothesis that the
scores carry no information about the test labels by permuting the *test*
labels while holding the scores fixed.  This differs from the E-alpha control
already reported in the manuscript, which permutes *training* labels and
therefore probes the protocol for leakage rather than the residual signal.

Part B (R2-3).  We test whether the spread of per-KL ROC-AUC exceeds what the
same test set would produce if the KL assignment were arbitrary, by permuting
the host-to-KL mapping while preserving the size of every KL slice.  We also
measure whether the per-KL ordering replicates across the two cluster-aware
splits.

Outputs
-------
``reports/g4_residual_permutation.csv``
``reports/g4_ktype_heterogeneity.csv``
``reports/g4_ktype_per_kl.csv``
"""
from __future__ import annotations

from common import ensure_path

ensure_path()

import argparse

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import PROCESSED_DIR, REPORTS_DIR, ensure_dirs

PRED_DIR = PROCESSED_DIR / "predictions"
KTYPE_TSV = PROCESSED_DIR / "ktypes_kaptive.tsv"
METHODS = ("esm650_xgb", "simple_xgb")
CLUSTER_SPLITS = ("rbp_cluster", "phage_component")


def _load(method: str, split_kind: str, seed: int) -> pd.DataFrame | None:
    p = PRED_DIR / f"predictions_{method}_{split_kind}_seed{seed}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def _fisher(pvals: list[float]) -> tuple[float, float]:
    """Fisher's method; p-values are clipped away from zero."""
    p = np.clip(np.asarray(pvals, dtype=float), 1e-12, 1.0)
    chi2 = -2.0 * np.log(p).sum()
    return float(chi2), float(stats.chi2.sf(chi2, df=2 * len(p)))


# ---------------------------------------------------------------------------
# Part A - residual signal
# ---------------------------------------------------------------------------
def residual_permutation(seeds: list[int], n_perm: int, rng_seed: int = 0) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        for split_kind in CLUSTER_SPLITS:
            for seed in seeds:
                d = _load(method, split_kind, seed)
                if d is None or d.empty:
                    continue
                y = d["label"].to_numpy().astype(int)
                s = d["score"].to_numpy(dtype=float)
                if y.sum() < 2 or y.sum() == len(y):
                    continue
                obs_pr = float(average_precision_score(y, s))
                obs_roc = float(roc_auc_score(y, s))
                prev = float(y.mean())

                rng = np.random.default_rng(rng_seed + seed)
                ge_pr = ge_roc = 0
                for _ in range(n_perm):
                    yp = rng.permutation(y)
                    if average_precision_score(yp, s) >= obs_pr:
                        ge_pr += 1
                    if roc_auc_score(yp, s) >= obs_roc:
                        ge_roc += 1
                rows.append({
                    "method": method, "split_kind": split_kind, "seed": seed,
                    "n_pairs": int(len(y)), "n_positives": int(y.sum()), "prevalence": prev,
                    "pr_auc": obs_pr, "pr_auc_lift": obs_pr / prev,
                    "p_perm_pr_auc": (1 + ge_pr) / (1 + n_perm),
                    "roc_auc": obs_roc,
                    "p_perm_roc_auc": (1 + ge_roc) / (1 + n_perm),
                })
                print(f"  A {method:14s} {split_kind:16s} seed{seed}  "
                      f"PR={obs_pr:.3f} ({obs_pr/prev:.1f}x) p={rows[-1]['p_perm_pr_auc']:.4f}",
                      flush=True)
    df = pd.DataFrame(rows)
    combos = []
    for (m, sk), sub in df.groupby(["method", "split_kind"]):
        chi2_pr, p_pr = _fisher(sub["p_perm_pr_auc"].tolist())
        chi2_roc, p_roc = _fisher(sub["p_perm_roc_auc"].tolist())
        combos.append({"method": m, "split_kind": sk, "seed": "fisher",
                       "n_pairs": int(sub["n_pairs"].sum()),
                       "n_positives": int(sub["n_positives"].sum()),
                       "prevalence": float(sub["prevalence"].mean()),
                       "pr_auc": float(sub["pr_auc"].mean()),
                       "pr_auc_lift": float(sub["pr_auc_lift"].mean()),
                       "p_perm_pr_auc": p_pr,
                       "roc_auc": float(sub["roc_auc"].mean()),
                       "p_perm_roc_auc": p_roc})
    return pd.concat([df, pd.DataFrame(combos)], ignore_index=True)


# ---------------------------------------------------------------------------
# Part B - KL heterogeneity
# ---------------------------------------------------------------------------
def _per_kl_auc(d: pd.DataFrame, kmap: dict[str, str], min_pos: int = 2) -> dict[str, float]:
    d = d.assign(k_type=[kmap.get(h, "unassigned") for h in d["host_id"]])
    out = {}
    for k, sub in d.groupby("k_type"):
        y = sub["label"].to_numpy().astype(int)
        if y.sum() < min_pos or (len(y) - y.sum()) < min_pos:
            continue
        out[k] = float(roc_auc_score(y, sub["score"].to_numpy(dtype=float)))
    return out


def ktype_heterogeneity(seeds: list[int], splits: tuple[str, ...], n_perm: int,
                        rng_seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pool the seeds before stratifying, because no single seed has enough KL slices.

    Under the cluster-aware splits a single seed leaves between 0 and 29
    evaluable KL slices, and two of the five phage-level seeds leave none.  We
    therefore concatenate the five test sets per split scheme.  The same host
    can occur in more than one seed's test set, so the pooled slices are not
    independent; the permutation null is built on the same pooled frame, which
    keeps the comparison internally consistent.
    """
    kt = pd.read_csv(KTYPE_TSV, sep="\t")[["host_id", "k_type"]]
    kmap = dict(zip(kt["host_id"], kt["k_type"], strict=True))

    het_rows, per_kl_rows = [], []
    for split_kind in splits:
        parts = [d for d in (_load("esm650_xgb", split_kind, s) for s in seeds)
                 if d is not None and not d.empty]
        if not parts:
            continue
        pooled = pd.concat(parts, ignore_index=True)
        obs = _per_kl_auc(pooled, kmap)
        if len(obs) < 3:
            print(f"  B {split_kind:16s} skipped: only {len(obs)} evaluable KL", flush=True)
            continue
        obs_sd = float(np.std(list(obs.values()), ddof=1))
        obs_range = float(max(obs.values()) - min(obs.values()))
        for k, v in obs.items():
            n = int((pooled.assign(k=[kmap.get(h, "unassigned") for h in pooled.host_id])
                     .query("k == @k").label == 1).sum())
            per_kl_rows.append({"split_kind": split_kind, "k_type": k,
                                "roc_auc": v, "n_positives_pooled": n})

        hosts = pooled["host_id"].unique()
        labels = [kmap.get(h, "unassigned") for h in hosts]
        rng = np.random.default_rng(rng_seed)
        ge_sd = ge_range = 0
        for _ in range(n_perm):
            shuffled = dict(zip(hosts, rng.permutation(labels)))
            nul = _per_kl_auc(pooled, shuffled)
            if len(nul) < 2:
                continue
            if np.std(list(nul.values()), ddof=1) >= obs_sd:
                ge_sd += 1
            if (max(nul.values()) - min(nul.values())) >= obs_range:
                ge_range += 1
        het_rows.append({
            "split_kind": split_kind, "n_seeds_pooled": len(parts),
            "n_pairs_pooled": int(len(pooled)), "n_kl_evaluable": len(obs),
            "obs_sd": obs_sd, "p_perm_sd": (1 + ge_sd) / (1 + n_perm),
            "obs_range": obs_range, "p_perm_range": (1 + ge_range) / (1 + n_perm),
        })
        print(f"  B {split_kind:16s} pooled  nKL={len(obs):2d} "
              f"sd={obs_sd:.3f} p={het_rows[-1]['p_perm_sd']:.4f} "
              f"range={obs_range:.3f} p={het_rows[-1]['p_perm_range']:.4f}", flush=True)
    return pd.DataFrame(het_rows), pd.DataFrame(per_kl_rows)


def main(seeds: list[int], n_perm_a: int, n_perm_b: int) -> None:
    ensure_dirs()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Part A: residual signal permutation test ===", flush=True)
    a = residual_permutation(seeds, n_perm_a)
    a.to_csv(REPORTS_DIR / "g4_residual_permutation.csv", index=False)
    print("\n--- Fisher-combined across seeds ---")
    print(a[a.seed == "fisher"][["method", "split_kind", "pr_auc", "pr_auc_lift",
                                 "p_perm_pr_auc", "roc_auc", "p_perm_roc_auc"]]
          .to_string(index=False), flush=True)

    print("\n=== Part B: KL heterogeneity permutation test ===", flush=True)
    splits = CLUSTER_SPLITS + ("random_pair",)
    het, per_kl = ktype_heterogeneity(seeds, splits, n_perm_b)
    het.to_csv(REPORTS_DIR / "g4_ktype_heterogeneity.csv", index=False)
    per_kl.to_csv(REPORTS_DIR / "g4_ktype_per_kl.csv", index=False)
    if not het.empty:
        print("\n--- per split (mean over seeds) ---")
        print(het.to_string(index=False))

    # does the per-KL ordering replicate across the two cluster-aware splits?
    if not per_kl.empty:
        m = per_kl.set_index(["split_kind", "k_type"]).roc_auc.unstack(0)
        if set(CLUSTER_SPLITS).issubset(m.columns):
            both = m[list(CLUSTER_SPLITS)].dropna()
            if len(both) >= 4:
                rho, p = stats.spearmanr(both.iloc[:, 0], both.iloc[:, 1])
                print(f"\nper-KL ordering, rbp_cluster vs phage_component: "
                      f"n={len(both)} Spearman rho={rho:.3f} p={p:.4f}")
    print("\ndone")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="*", default=[42, 43, 44, 45, 46])
    parser.add_argument("--n-perm-a", type=int, default=10000)
    parser.add_argument("--n-perm-b", type=int, default=1000)
    args = parser.parse_args()
    main(args.seeds, args.n_perm_a, args.n_perm_b)
