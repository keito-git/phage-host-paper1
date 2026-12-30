"""Handling editor request (2026-12-30), step 1: assemble the query set.

The editor asks for the distribution of sequence similarity between our proteins and the
ESM-2 pretraining data, and for an analysis stratified by that similarity. Step 1 writes a
single FASTA holding every protein the benchmark uses: the 274 phage receptor-binding
proteins and the 3880 host K-locus proteins. IDs are namespaced so that the search output
can be mapped back to phage_id / host_id without re-parsing the sources.

Usage: python3 -I code/scripts/r4_build_query_fasta.py
Writes: data/cache/r4_uniref_query/query.fasta
"""
from __future__ import annotations

import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RBP_FASTA = ROOT / "data" / "cache" / "mmseqs_cluster" / "input.fasta"
HOST_FAA = ROOT / "data" / "cache" / "locibase_host_proteins.faa"
OUT_DIR = ROOT / "data" / "cache" / "r4_uniref_query"


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    name, chunks = None, []
    with io.open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(chunks)))
                name, chunks = line[1:].strip(), []
            elif line:
                chunks.append(line.strip())
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rbp = read_fasta(RBP_FASTA)
    host = read_fasta(HOST_FAA)

    out = OUT_DIR / "query.fasta"
    meta = {"rbp": {}, "host": {}}
    with io.open(out, "w", encoding="utf-8") as fh:
        for name, seq in rbp:
            qid = f"rbp|{name}"
            meta["rbp"][qid] = {"phage_id": name.split("::")[0], "length": len(seq)}
            fh.write(f">{qid}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i:i + 60] + "\n")
        for name, seq in host:
            qid = f"host|{name}"
            meta["host"][qid] = {"host_id": name.split("__prot")[0], "length": len(seq)}
            fh.write(f">{qid}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i:i + 60] + "\n")

    (OUT_DIR / "query_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    n_phage = len({v["phage_id"] for v in meta["rbp"].values()})
    n_host = len({v["host_id"] for v in meta["host"].values()})
    print(f"receptor-binding proteins : {len(rbp)} from {n_phage} phages")
    print(f"host K-locus proteins     : {len(host)} from {n_host} hosts")
    print(f"total queries             : {len(rbp) + len(host)}")
    print(f"written                   : {out}")


if __name__ == "__main__":
    main()
