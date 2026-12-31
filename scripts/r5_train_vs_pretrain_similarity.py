"""Reviewer request (JBCB-1608R2, major comment 4): separate similarity to the supervised
training data from similarity to the pretraining corpus.

The reviewer asks for a comparison between two groups of test pairs:

  A. low similarity to the supervised training data, HIGH similarity to the pretraining corpus
  B. low similarity to the supervised training data, LOW  similarity to the pretraining corpus

If pretraining exposure helps, group A should score better than group B. Both thresholds the
reviewer names (30% and 40%) are evaluated, counts are reported as counts rather than
percentages, and the number of distinct phages behind the pairs is reported alongside, because
one phage contributes many pairs.

The similarity measure is deliberately identical on both sides of the comparison: MMseqs2
easy-search at maximum sensitivity, hits filtered to at least MIN_QCOV query coverage, and the
maximum identity over the surviving hits. The only thing that changes is the target database -
the training partition here, the archived UniRef release in r4_identity_stratified.py.

How similarity is assigned to a test pair: a pair is (phage, host). The phage side is the
entity the splits generalise over, so the pair takes the identity of its phage, defined as the
maximum over the receptor-binding proteins that phage carries against the receptor-binding
proteins of the phages in the training partition. The host side is reported separately rather
than merged in, because in four of the five schemes every host appears in training by
construction, so the host-side value is ~100% for every pair and would mask the phage side.

Usage: python3 -I code/scripts/r5_train_vs_pretrain_similarity.py
Writes: reports/revision_jbcb_2027/r5_train_similarity_per_entity.csv
        reports/revision_jbcb_2027/r5_pretrain_advantage.json
        reports/revision_jbcb_2027/r5_pretrain_advantage.md
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
QUERY_DIR = ROOT / "data" / "cache" / "r4_uniref_query"
SPLITS = ROOT / "data" / "processed" / "splits"
PRED = ROOT / "data" / "processed" / "predictions"
OUT = ROOT / "reports" / "revision_jbcb_2027"
CACHE = ROOT / "data" / "cache" / "r5_train_similarity"

MMSEQS = shutil.which("mmseqs") or "/opt/homebrew/bin/mmseqs"
SEEDS = [42, 43, 44, 45, 46]
# Same identity definition as the pretraining search, so the two sides are comparable.
MIN_QCOV = 0.5
SENSITIVITY = "7.5"
MAX_SEQS = "1000"
EVALUE = "1e-3"
THRESHOLDS = [30.0, 40.0]

# split name in the paper -> the parquet that holds its train/val/test assignment
SPLIT_FILES = {
    "random_pair": "control_random_pair_seed{seed}.parquet",
    "phage_random": "control_phage_random_seed{seed}.parquet",
    "klocus_group": "control_klocus_group_seed{seed}.parquet",
    "phage_component": "phage_split_id0.5_seed{seed}.parquet",
    "rbp_cluster": "split_id0.5_seed{seed}.parquet",
}
METHODS = ["esm650_xgb", "esm650_logreg", "simple_xgb", "simple_logreg"]
PRETRAINED = {"esm650_xgb", "esm650_logreg"}


# --------------------------------------------------------------------------- sequences
def read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    name, chunks = None, []
    with io.open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(chunks)
                name, chunks = line[1:].strip(), []
            elif line:
                chunks.append(line.strip())
    if name is not None:
        seqs[name] = "".join(chunks)
    return seqs


def write_fasta(path: Path, seqs: dict[str, str], ids: list[str]) -> int:
    with io.open(path, "w", encoding="utf-8") as fh:
        for qid in ids:
            seq = seqs[qid]
            fh.write(f">{qid}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i:i + 60] + "\n")
    return len(ids)


def search_max_identity(query_ids: list[str], target_ids: list[str],
                        seqs: dict[str, str], tag: str) -> dict[str, float]:
    """Maximum identity of every query against the target set, as a percentage.

    A query with no hit covering at least MIN_QCOV of it scores 0.0: nothing in the target
    set aligns over enough of it to call it similar.
    """
    out = {qid: 0.0 for qid in query_ids}
    if not query_ids or not target_ids:
        return out
    cached = CACHE / f"{tag}.tsv"
    if not cached.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            q, t = td / "q.fasta", td / "t.fasta"
            write_fasta(q, seqs, query_ids)
            write_fasta(t, seqs, target_ids)
            hits = td / "hits.tsv"
            cmd = [MMSEQS, "easy-search", str(q), str(t), str(hits), str(td / "tmp"),
                   "-s", SENSITIVITY, "--max-seqs", MAX_SEQS, "-e", EVALUE,
                   "--format-output",
                   "query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue,bits"]
            subprocess.run(cmd, check=True, capture_output=True)
            shutil.copy(hits, cached)
    cols = ["query", "target", "fident", "alnlen", "qlen", "tlen",
            "qcov", "tcov", "evalue", "bits"]
    df = pd.read_csv(cached, sep="\t", names=cols)
    if len(df):
        # Self-hits are kept on purpose. The target set holds only training-partition
        # proteins, so a query that matches itself is a protein that really is in the
        # training data; that is the leakage being measured, not an artefact.
        df = df[df["qcov"] >= MIN_QCOV]
        for qid, val in df.groupby("query")["fident"].max().items():
            if qid in out:
                out[qid] = float(val) * 100.0
    return out


# --------------------------------------------------------------------------- pretraining side
def pretrain_identity(corpus: str) -> tuple[dict[str, float], dict[str, float]]:
    """Per-phage and per-host maximum identity to the archived pretraining corpus."""
    suffix = "" if corpus == "uniref50" else "_uniref90"
    df = pd.read_csv(OUT / f"r4_identity_per_protein{suffix}.csv")
    phage, host = {}, {}
    for _, r in df.iterrows():
        tgt = phage if r["kind"] == "rbp" else host
        key = r["entity_id"]
        tgt[key] = max(tgt.get(key, 0.0), float(r["identity_pct"]))
    return phage, host


def load_predictions(method: str, split: str, seed: int) -> pd.DataFrame:
    f = PRED / f"predictions_{method}_{split}_seed{seed}.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def group_scores(sub: pd.DataFrame) -> dict:
    d = {"n_pairs": int(len(sub)),
         "n_pos": int(sub["label"].sum()) if len(sub) else 0,
         "n_phages": int(sub["phage_id"].nunique()) if len(sub) else 0,
         "roc_auc": None, "pr_auc": None}
    if len(sub) and sub["label"].nunique() >= 2:
        d["roc_auc"] = float(roc_auc_score(sub["label"], sub["score"]))
        d["pr_auc"] = float(average_precision_score(sub["label"], sub["score"]))
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seqs = read_fasta(QUERY_DIR / "query.fasta")
    meta = json.loads((QUERY_DIR / "query_meta.json").read_text(encoding="utf-8"))
    rbp_of_phage: dict[str, list[str]] = {}
    for qid, info in meta["rbp"].items():
        rbp_of_phage.setdefault(info["phage_id"], []).append(qid)
    prot_of_host: dict[str, list[str]] = {}
    for qid, info in meta["host"].items():
        prot_of_host.setdefault(info["host_id"], []).append(qid)

    # ---- similarity of every test entity to the supervised training partition
    rows = []
    train_sim: dict[tuple[str, int], tuple[dict, dict]] = {}
    for split, pattern in SPLIT_FILES.items():
        for seed in SEEDS:
            sp = pd.read_parquet(SPLITS / pattern.format(seed=seed))
            tr_ph = set(sp.loc[sp["split"] == "train", "phage_id"])
            te_ph = set(sp.loc[sp["split"] == "test", "phage_id"])
            tr_ho = set(sp.loc[sp["split"] == "train", "host_id"])
            te_ho = set(sp.loc[sp["split"] == "test", "host_id"])

            q = [i for p in sorted(te_ph) for i in rbp_of_phage.get(p, [])]
            t = [i for p in sorted(tr_ph) for i in rbp_of_phage.get(p, [])]
            per_prot = search_max_identity(q, t, seqs, f"rbp_{split}_seed{seed}")
            phage_sim: dict[str, float] = {}
            for qid, v in per_prot.items():
                pid = meta["rbp"][qid]["phage_id"]
                phage_sim[pid] = max(phage_sim.get(pid, 0.0), v)

            q = [i for h in sorted(te_ho) for i in prot_of_host.get(h, [])]
            t = [i for h in sorted(tr_ho) for i in prot_of_host.get(h, [])]
            per_prot_h = search_max_identity(q, t, seqs, f"host_{split}_seed{seed}")
            host_sim: dict[str, float] = {}
            for qid, v in per_prot_h.items():
                hid = meta["host"][qid]["host_id"]
                host_sim[hid] = max(host_sim.get(hid, 0.0), v)

            train_sim[(split, seed)] = (phage_sim, host_sim)
            for pid, v in phage_sim.items():
                rows.append({"split": split, "seed": seed, "kind": "phage",
                             "entity_id": pid, "train_identity_pct": round(v, 3)})
            for hid, v in host_sim.items():
                rows.append({"split": split, "seed": seed, "kind": "host",
                             "entity_id": hid, "train_identity_pct": round(v, 3)})
            print(f"{split:16s} seed{seed}  test phages {len(te_ph):3d} "
                  f"(train {len(tr_ph):3d})  test hosts {len(te_ho):3d}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "r5_train_similarity_per_entity.csv", index=False)

    # ---- the reviewer's comparison
    result = {"min_query_coverage": MIN_QCOV, "thresholds": THRESHOLDS,
              "pair_similarity_rule": "phage side: max identity of the phage's RBPs to the "
                                      "RBPs of training-partition phages",
              "corpora": {}}
    for corpus in ["uniref50", "uniref90"]:
        pre_phage, _ = pretrain_identity(corpus)
        per_corpus = []
        for split in SPLIT_FILES:
            for method in METHODS:
                frames = []
                for seed in SEEDS:
                    df = load_predictions(method, split, seed)
                    if not len(df):
                        continue
                    phage_sim, _ = train_sim[(split, seed)]
                    df = df.copy()
                    df["train_sim"] = df["phage_id"].map(phage_sim).fillna(0.0)
                    df["pre_sim"] = df["phage_id"].map(pre_phage).fillna(0.0)
                    frames.append(df)
                if not frames:
                    continue
                pooled = pd.concat(frames, ignore_index=True)
                for thr in THRESHOLDS:
                    low_train = pooled[pooled["train_sim"] < thr]
                    a = low_train[low_train["pre_sim"] >= thr]
                    b = low_train[low_train["pre_sim"] < thr]
                    per_corpus.append({
                        "split": split, "method": method,
                        "uses_pretraining": method in PRETRAINED,
                        "threshold_pct": thr,
                        "n_test_pairs_total": int(len(pooled)),
                        "n_low_train_similarity": int(len(low_train)),
                        "group_A_high_pretrain": group_scores(a),
                        "group_B_low_pretrain": group_scores(b)})
        result["corpora"][corpus] = per_corpus
    (OUT / "r5_pretrain_advantage.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")

    # ---- a readable summary
    lines = ["# Does similarity to the pretraining corpus help when similarity to the "
             "supervised training data is low?", "",
             "Group A: test pairs below the threshold against the training partition and at or "
             "above it against the pretraining corpus.",
             "Group B: test pairs below the threshold against both.",
             "Counts are pairs; `phages` is the number of distinct phages behind them.", ""]
    for corpus, recs in result["corpora"].items():
        lines += [f"## {corpus}", ""]
        for thr in THRESHOLDS:
            lines += [f"### threshold {thr:.0f}%", "",
                      "| split | method | pretraining | low-train pairs | A pairs | A phages | "
                      "A ROC-AUC | B pairs | B phages | B ROC-AUC |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
            for r in recs:
                if r["threshold_pct"] != thr:
                    continue
                a, b = r["group_A_high_pretrain"], r["group_B_low_pretrain"]
                fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
                lines.append(f"| {r['split']} | {r['method']} | "
                             f"{'yes' if r['uses_pretraining'] else 'no'} | "
                             f"{r['n_low_train_similarity']} | {a['n_pairs']} | "
                             f"{a['n_phages']} | {fmt(a['roc_auc'])} | {b['n_pairs']} | "
                             f"{b['n_phages']} | {fmt(b['roc_auc'])} |")
            lines.append("")
    (OUT / "r5_pretrain_advantage.md").write_text("\n".join(lines), encoding="utf-8")
    print("written:", OUT / "r5_pretrain_advantage.md")


if __name__ == "__main__":
    main()
