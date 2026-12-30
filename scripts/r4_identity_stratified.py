"""Handling editor request (2026-12-30), step 3: stratify performance by similarity to the
ESM-2 pretraining data.

The editor's point is that an exact-sequence check is not enough, because a homolog in the
pretraining corpus is sufficient to leak information. This script turns the MMseqs2 search
against UniRef50 2021_04 into (a) the distribution of maximum sequence identity to that
corpus and (b) ROC-AUC stratified by identity band.

The test the editor's hypothesis has to pass: if pretraining exposure drove our numbers, the
ESM-2 models should gain more over the pretraining-free baselines as identity rises. The
baselines (simple_xgb, kmer_markov, homology_1nn) never see the corpus, so they act as the
control at every band.

The editor asks about "training/test proteins", so the distribution is reported for the
training and the test side of every split separately, not only for the corpus as a whole.

A pair is assigned the maximum identity over the phage's receptor-binding proteins
(phage side) and, separately, over the host's K-locus proteins (host side).

The same analysis runs against either corpus. UniRef50 is the default; setting R4_CORPUS to
uniref90 reads the UniRef90 hits instead and tags every output file with that corpus name, so
the two sets of results sit side by side instead of overwriting each other.

Usage: python3 -I code/scripts/r4_identity_stratified.py
       R4_CORPUS=uniref90 python3 -I code/scripts/r4_identity_stratified.py
Writes: reports/revision_jbcb_2027/r4_identity_stratified.{json,md}
        reports/revision_jbcb_2027/r4_identity_distribution.json
        reports/revision_jbcb_2027/r4_identity_train_test.json
        reports/revision_jbcb_2027/r4_identity_per_protein.csv
        (with _uniref90 before the extension when R4_CORPUS=uniref90)
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
CORPUS = os.environ.get("R4_CORPUS", "uniref50").lower()
if CORPUS not in {"uniref50", "uniref90"}:
    raise SystemExit(f"R4_CORPUS must be uniref50 or uniref90, not {CORPUS!r}")
# The query set is shared; only the hits differ, so UniRef90 keeps its own cache directory.
QDIR = ROOT / "data" / "cache" / ("r4_uniref_query" if CORPUS == "uniref50"
                                  else "r4_uniref90_query")
QUERY_DIR = ROOT / "data" / "cache" / "r4_uniref_query"
PRED = ROOT / "data" / "processed" / "predictions"
OUT = ROOT / "reports" / "revision_jbcb_2027"
SUFFIX = "" if CORPUS == "uniref50" else "_uniref90"


def out_path(name: str) -> Path:
    """Insert the corpus tag before the extension so the two runs do not collide."""
    stem, _, ext = name.rpartition(".")
    return OUT / f"{stem}{SUFFIX}.{ext}"

SEEDS = [42, 43, 44, 45, 46]
SPLITS = ["random_pair", "phage_random", "klocus_group", "phage_component", "rbp_cluster"]
# esm650_* consume ESM-2 embeddings; the rest never touch the pretraining corpus.
# The paper's six benchmark methods. homology_1nn and kmer_markov were only run under the
# two cluster-aware splits, so they are absent (n/a) elsewhere by design.
METHODS = ["esm650_xgb", "esm650_logreg", "simple_xgb", "simple_logreg",
           "homology_1nn", "kmer_markov"]
PRETRAINED = {"esm650_xgb", "esm650_logreg"}

# Minimum share of the query that must align before an identity is believed. A short local
# match at high identity says little about whether the protein itself was seen.
MIN_QCOV = 0.5
BANDS = [(0, 30), (30, 50), (50, 70), (70, 90), (90, 100.01)]


def band_label(lo: float, hi: float) -> str:
    return "<30%" if lo == 0 else (">=90%" if lo == 90 else f"{int(lo)}-{int(hi)}%")


def summarise(values: list[float]) -> dict:
    """Identity distribution of one group of proteins: centre, range and band counts."""
    a = np.asarray(values, dtype=float)
    hist = {band_label(lo, hi): int(((a >= lo) & (a < hi)).sum()) for lo, hi in BANDS}
    return {"n": int(a.size), "median": float(np.median(a)) if a.size else None,
            "mean": float(a.mean()) if a.size else None,
            "min": float(a.min()) if a.size else None,
            "max": float(a.max()) if a.size else None, "bands": hist}


def load_max_identity() -> pd.DataFrame:
    """Best identity per query protein, as a percentage."""
    cols = ["query", "target", "fident", "alnlen", "qlen", "tlen",
            "qcov", "tcov", "evalue", "bits"]
    hits = pd.read_csv(QDIR / "hits_all.tsv", sep="\t", names=cols)
    hits = hits[hits["qcov"] >= MIN_QCOV]
    best = (hits.sort_values("fident", ascending=False)
                .groupby("query", as_index=False)
                .first()[["query", "target", "fident", "qcov", "evalue", "bits"]])
    best["identity_pct"] = best["fident"] * 100.0
    return best


def assign_identity(best: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    """Map phage_id and host_id to the maximum identity over their proteins.

    A protein with no qualifying hit is treated as 0% identity: nothing in the corpus
    aligns over at least half of it.
    """
    meta = json.loads((QUERY_DIR / "query_meta.json").read_text(encoding="utf-8"))
    ident = dict(zip(best["query"], best["identity_pct"]))

    phage: dict[str, float] = {}
    for qid, info in meta["rbp"].items():
        v = ident.get(qid, 0.0)
        pid = info["phage_id"]
        phage[pid] = max(phage.get(pid, 0.0), v)

    host: dict[str, float] = {}
    for qid, info in meta["host"].items():
        v = ident.get(qid, 0.0)
        hid = info["host_id"]
        host[hid] = max(host.get(hid, 0.0), v)
    return phage, host


def load_predictions(method: str, split: str) -> pd.DataFrame:
    frames = []
    for seed in SEEDS:
        f = PRED / f"predictions_{method}_{split}_seed{seed}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def scores(sub: pd.DataFrame) -> dict:
    if len(sub) == 0 or sub["label"].nunique() < 2:
        return {"n_pairs": int(len(sub)), "n_pos": int(sub["label"].sum()) if len(sub) else 0,
                "roc_auc": None, "pr_auc": None}
    return {"n_pairs": int(len(sub)), "n_pos": int(sub["label"].sum()),
            "roc_auc": float(roc_auc_score(sub["label"], sub["score"])),
            "pr_auc": float(average_precision_score(sub["label"], sub["score"]))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    best = load_max_identity()
    phage_ident, host_ident = assign_identity(best)
    meta = json.loads((QUERY_DIR / "query_meta.json").read_text(encoding="utf-8"))

    # (a) distribution of maximum identity, per protein and per phage/host
    ident = dict(zip(best["query"], best["identity_pct"]))
    rbp_vals = [ident.get(q, 0.0) for q in meta["rbp"]]
    host_vals = [ident.get(q, 0.0) for q in meta["host"]]
    dist = {
        "target_release": "UniRef50 2021_04 (ESM-2 esm2_t33_650M_UR50D pretraining release)",
        "min_query_coverage": MIN_QCOV,
        "receptor_binding_proteins": summarise(rbp_vals),
        "host_k_locus_proteins": summarise(host_vals),
        "per_phage_max": summarise(list(phage_ident.values())),
        "per_host_max": summarise(list(host_ident.values())),
    }
    (out_path("r4_identity_distribution.json")).write_text(
        json.dumps(dist, indent=2, ensure_ascii=False), encoding="utf-8")

    # Per-protein identities, so the supplementary figure can show the whole distribution
    # rather than only the band counts.
    hit_meta = {q: (t, c, e) for q, t, c, e in zip(best["query"], best["target"],
                                                   best["qcov"], best["evalue"])}
    per_protein = []
    for kind, key in [("rbp", "phage_id"), ("host", "host_id")]:
        for q, info in meta[kind].items():
            t, c, e = hit_meta.get(q, ("", 0.0, float("nan")))
            per_protein.append({"query": q, "kind": kind, "entity_id": info[key],
                                "identity_pct": ident.get(q, 0.0), "best_target": t,
                                "qcov": c, "evalue": e})
    pd.DataFrame(per_protein).to_csv(out_path("r4_identity_per_protein.csv"), index=False)

    # (b) ROC-AUC stratified by identity band
    rows = []
    for method in METHODS:
        for split in SPLITS:
            df = load_predictions(method, split)
            if df.empty:
                continue
            df["phage_identity"] = df["phage_id"].map(phage_ident).fillna(0.0)
            df["host_identity"] = df["host_id"].map(host_ident).fillna(0.0)
            for side, col in [("phage", "phage_identity"), ("host", "host_identity")]:
                for lo, hi in BANDS:
                    sub = df[(df[col] >= lo) & (df[col] < hi)]
                    rows.append({"method": method, "split": split, "side": side,
                                 "band": band_label(lo, hi),
                                 "uses_pretraining": method in PRETRAINED, **scores(sub)})

    # (c) the editor asked about "training/test proteins": report both sides of every split.
    #     The stored prediction files hold the held-out pairs, so the test proteins of a
    #     split/seed are the ones appearing there and the training proteins are the rest.
    all_phages = {v["phage_id"] for v in meta["rbp"].values()}
    all_hosts = {v["host_id"] for v in meta["host"].values()}
    train_test = {"min_query_coverage": MIN_QCOV, "splits": []}
    for split in SPLITS:
        ref = load_predictions("esm650_xgb", split)
        if ref.empty:
            continue
        entry = {"split": split, "seeds": []}
        for seed in SEEDS:
            s_ = ref[ref["seed"] == seed]
            if s_.empty:
                continue
            te_ph, te_ho = set(s_["phage_id"]), set(s_["host_id"])
            entry["seeds"].append({
                "seed": int(seed),
                "test_phages": summarise([phage_ident.get(p, 0.0) for p in te_ph]),
                "train_phages": summarise([phage_ident.get(p, 0.0) for p in all_phages - te_ph]),
                "test_hosts": summarise([host_ident.get(h, 0.0) for h in te_ho]),
                "train_hosts": summarise([host_ident.get(h, 0.0) for h in all_hosts - te_ho]),
            })
        pooled_te_ph = set(ref["phage_id"])
        pooled_te_ho = set(ref["host_id"])
        entry["pooled"] = {
            "test_phages": summarise([phage_ident.get(p, 0.0) for p in pooled_te_ph]),
            "train_phages": summarise([phage_ident.get(p, 0.0) for p in all_phages - pooled_te_ph]),
            "test_hosts": summarise([host_ident.get(h, 0.0) for h in pooled_te_ho]),
            "train_hosts": summarise([host_ident.get(h, 0.0) for h in all_hosts - pooled_te_ho]),
        }
        train_test["splits"].append(entry)
    (out_path("r4_identity_train_test.json")).write_text(
        json.dumps(train_test, indent=2, ensure_ascii=False), encoding="utf-8")

    # (d) identity as a continuous variable, not only in bands. If exposure drove accuracy,
    #     a phage whose proteins sit closer to the corpus should be predicted better, and the
    #     effect should be stronger for the ESM-2 models than for the pretraining-free ones.
    continuous = []
    for method in METHODS:
        for split in SPLITS:
            df = load_predictions(method, split)
            if df.empty:
                continue
            df["phage_identity"] = df["phage_id"].map(phage_ident).fillna(0.0)
            per = []
            for pid, g in df.groupby("phage_id"):
                if g["label"].nunique() > 1:
                    per.append((phage_ident.get(pid, 0.0),
                                roc_auc_score(g["label"], g["score"])))
            if len(per) >= 5:
                x = np.array([p[0] for p in per]); y = np.array([p[1] for p in per])
                rho, pval = spearmanr(x, y)
                continuous.append({"method": method, "split": split,
                                   "uses_pretraining": method in PRETRAINED,
                                   "n_phages": len(per), "spearman_rho": float(rho),
                                   "p_value": float(pval)})
            else:
                continuous.append({"method": method, "split": split,
                                   "uses_pretraining": method in PRETRAINED,
                                   "n_phages": len(per), "spearman_rho": None,
                                   "p_value": None})

    result = {"distribution": dist, "train_test": train_test,
              "per_phage_identity_vs_auc": continuous, "stratified": rows}
    (out_path("r4_identity_stratified.json")).write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown summary: the phage side, which is where the editor's concern bites.
    lines = ["# Performance stratified by sequence identity to the ESM-2 pretraining corpus",
             "",
             f"Target: {dist['target_release']}. Identity is the best MMseqs2 identity over "
             f"hits covering at least {int(MIN_QCOV * 100)}% of the query; a protein with no "
             "such hit counts as 0%.", ""]
    t = pd.DataFrame(rows)
    for split in SPLITS:
        lines += [f"## {split} (phage side)", "",
                  "| method | pretraining | " + " | ".join(band_label(*b) for b in BANDS) + " |",
                  "|---|---|" + "---|" * len(BANDS)]
        for method in METHODS:
            s = t[(t["method"] == method) & (t["split"] == split) & (t["side"] == "phage")]
            cells = []
            for lo, hi in BANDS:
                r = s[s["band"] == band_label(lo, hi)]
                v = None if r.empty else r.iloc[0]["roc_auc"]
                n = 0 if r.empty else int(r.iloc[0]["n_pairs"])
                if v is None or pd.isna(v):
                    cells.append("-" if n == 0 and not r.empty else "n/a")
                else:
                    cells.append(f"{v:.3f} (n={n})")
            flag = "yes" if method in PRETRAINED else "no"
            lines.append(f"| {method} | {flag} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Identity as a continuous variable (per-phage ROC-AUC vs identity)", "",
              "Spearman correlation between a phage's maximum identity to the corpus and the "
              "ROC-AUC obtained for that phage's pairs. Leakage predicts a positive "
              "correlation that is stronger for the ESM-2 models.", "",
              "| method | pretraining | " + " | ".join(SPLITS) + " |",
              "|---|---|" + "---|" * len(SPLITS)]
    c = pd.DataFrame(continuous)
    for method in METHODS:
        cells = []
        for split in SPLITS:
            r = c[(c["method"] == method) & (c["split"] == split)]
            if r.empty or r.iloc[0]["spearman_rho"] is None or pd.isna(r.iloc[0]["spearman_rho"]):
                cells.append("n/a")
            else:
                cells.append(f"{r.iloc[0]['spearman_rho']:+.3f} (p={r.iloc[0]['p_value']:.3f},"
                             f" n={int(r.iloc[0]['n_phages'])})")
        flag = "yes" if method in PRETRAINED else "no"
        lines.append(f"| {method} | {flag} | " + " | ".join(cells) + " |")
    lines.append("")
    (out_path("r4_identity_stratified.md")).write_text("\n".join(lines), encoding="utf-8")

    print(f"queries with a qualifying hit : {len(best)} / {len(meta['rbp']) + len(meta['host'])}")
    print(f"RBP median identity           : {dist['receptor_binding_proteins']['median']}")
    print(f"host protein median identity  : {dist['host_k_locus_proteins']['median']}")
    print(f"written                       : {OUT / 'r4_identity_stratified.md'}")


if __name__ == "__main__":
    main()
