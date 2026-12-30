"""Reviewer request 2 (JBCB-1608): sensitivity of the phage-level split to very small test sets.

The phage-level connected-component split leaves only 3-6 test phages per seed. The reviewer
asks how the results change when phages represented in very small test sets are excluded.
We answer with two re-analyses of the stored per-pair predictions, so no model is retrained:

  (a) leave-one-phage-out jackknife within each test set, which measures how much the reported
      value depends on which phages happen to be included;
  (b) a restricted pooling that keeps only the seeds whose test set holds at least five phages.

Usage: python3 code/scripts/r1_small_testset_sensitivity.py
Writes: reports/revision_jbcb_2027/r1_small_testset_sensitivity.{json,md}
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
MIN_PHAGES = 5  # threshold for the restricted pooling in (b)


def metrics(df: pd.DataFrame) -> dict[str, float] | None:
    """ROC-AUC and PR-AUC, or None when a class is absent."""
    y, s = df["label"].to_numpy(), df["score"].to_numpy()
    if y.min() == y.max():
        return None
    return {
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "n_pairs": int(len(df)),
        "n_pos": int(y.sum()),
        "pos_rate": float(y.mean()),
    }


def load(method: str, split: str, seed: int) -> pd.DataFrame | None:
    f = PRED / f"predictions_{method}_{split}_seed{seed}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result: dict = {"min_phages_for_restricted_pool": MIN_PHAGES, "per_run": [], "summary": {}}

    for split in SPLITS:
        for method in METHODS:
            rows = []
            for seed in SEEDS:
                df = load(method, split, seed)
                if df is None:
                    continue
                phages = sorted(df["phage_id"].unique())
                full = metrics(df)
                if full is None:
                    continue

                # (a) leave-one-phage-out jackknife
                jack = []
                for p in phages:
                    m = metrics(df[df["phage_id"] != p])
                    if m is not None:
                        jack.append({"dropped_phage": p, **m})

                rows.append(
                    {
                        "method": method,
                        "split": split,
                        "seed": seed,
                        "n_test_phages": len(phages),
                        "full": full,
                        "jackknife": jack,
                        "jack_roc_min": min((j["roc_auc"] for j in jack), default=None),
                        "jack_roc_max": max((j["roc_auc"] for j in jack), default=None),
                        "jack_pr_min": min((j["pr_auc"] for j in jack), default=None),
                        "jack_pr_max": max((j["pr_auc"] for j in jack), default=None),
                    }
                )
            result["per_run"].extend(rows)

            if not rows:
                continue
            allr = pd.Series([r["full"]["roc_auc"] for r in rows])
            allp = pd.Series([r["full"]["pr_auc"] for r in rows])
            keep = [r for r in rows if r["n_test_phages"] >= MIN_PHAGES]
            kr = pd.Series([r["full"]["roc_auc"] for r in keep]) if keep else pd.Series(dtype=float)
            kp = pd.Series([r["full"]["pr_auc"] for r in keep]) if keep else pd.Series(dtype=float)

            result["summary"][f"{method}|{split}"] = {
                "all_seeds": {
                    "n_seeds": len(rows),
                    "roc_mean": float(allr.mean()), "roc_std": float(allr.std(ddof=1)) if len(allr) > 1 else None,
                    "pr_mean": float(allp.mean()), "pr_std": float(allp.std(ddof=1)) if len(allp) > 1 else None,
                },
                "restricted": {
                    "n_seeds": len(keep),
                    "seeds": [r["seed"] for r in keep],
                    "roc_mean": float(kr.mean()) if len(kr) else None,
                    "roc_std": float(kr.std(ddof=1)) if len(kr) > 1 else None,
                    "pr_mean": float(kp.mean()) if len(kp) else None,
                    "pr_std": float(kp.std(ddof=1)) if len(kp) > 1 else None,
                },
                "jackknife_roc_span": {
                    "max_within_seed_span": float(
                        max(r["jack_roc_max"] - r["jack_roc_min"] for r in rows if r["jack_roc_max"] is not None)
                    ),
                },
            }

    (OUT / "r1_small_testset_sensitivity.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = ["# Reviewer request 2: sensitivity to very small test sets", ""]
    for key, s in result["summary"].items():
        m, sp = key.split("|")
        lines += [
            f"## {m} / {sp}",
            "",
            f"- all seeds (n={s['all_seeds']['n_seeds']}): "
            f"ROC-AUC {s['all_seeds']['roc_mean']:.3f} +/- {s['all_seeds']['roc_std']:.3f}, "
            f"PR-AUC {s['all_seeds']['pr_mean']:.3f} +/- {s['all_seeds']['pr_std']:.3f}",
        ]
        r = s["restricted"]
        if r["n_seeds"]:
            std = f" +/- {r['roc_std']:.3f}" if r["roc_std"] is not None else ""
            pstd = f" +/- {r['pr_std']:.3f}" if r["pr_std"] is not None else ""
            lines.append(
                f"- test sets with >= {MIN_PHAGES} phages (seeds {r['seeds']}): "
                f"ROC-AUC {r['roc_mean']:.3f}{std}, PR-AUC {r['pr_mean']:.3f}{pstd}"
            )
        else:
            lines.append(f"- test sets with >= {MIN_PHAGES} phages: none")
        lines += [
            f"- widest leave-one-phage-out ROC-AUC span within a single seed: "
            f"{s['jackknife_roc_span']['max_within_seed_span']:.3f}",
            "",
        ]
    (OUT / "r1_small_testset_sensitivity.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
