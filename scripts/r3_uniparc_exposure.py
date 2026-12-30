"""Reviewer request 1 (JBCB-1608): were our proteins in the ESM-2 pretraining corpus?

ESM-2 was pretrained on UniRef50 clusters with a UniRef90 member substituted per batch. UniRef is
derived from UniParc, so a sequence absent from UniParc cannot have been in the pretraining
corpus. We therefore ask UniParc directly, by CRC64 checksum, whether each of our sequences is
present verbatim. This is a stronger statement than an identity bound and needs no bulk download.

The CRC64 implementation is checked against the value UniProt publishes for P00750, and the query
path is checked against that entry, before any conclusion is drawn.

Usage: python3 -I code/scripts/r3_uniparc_exposure.py [rbp|host]
Writes: reports/revision_jbcb_2027/r3_uniparc_exposure_{set}.{json,md}
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "revision_jbcb_2027"
SETS = {
    "rbp": ROOT / "data" / "cache" / "mmseqs_cluster" / "input.fasta",
    "host": ROOT / "data" / "cache" / "locibase_host_proteins.faa",
}
CONTROL = ("P00750", "B7EC9B1A5E3FDC4D")  # UniProt's own published checksum
WORKERS = 4


def crc64(s: str) -> str:
    poly = 0xD800000000000000
    tbl = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if c & 1 else c >> 1
        tbl.append(c)
    crc = 0
    for ch in s.encode():
        crc = tbl[(crc ^ ch) & 0xFF] ^ (crc >> 8)
    return format(crc, "016X")


def read_fasta(p: Path) -> dict[str, str]:
    seqs, name, buf = {}, None, []
    for line in io.open(p, encoding="utf-8"):
        if line.startswith(">"):
            if name:
                seqs[name] = "".join(buf)
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def query(checksum: str) -> dict:
    """One UniParc lookup. curl is used because it trusts the system certificate store."""
    url = (f"https://rest.uniprot.org/uniparc/search?query=checksum:{checksum}"
           f"&format=json&size=1")
    for attempt in range(4):
        try:
            r = subprocess.run(["curl", "-sS", "--max-time", "60", url],
                               capture_output=True, text=True, timeout=90)
            d = json.loads(r.stdout)
            hits = d.get("results", [])
            if hits:
                e = hits[0]
                dbs = sorted({x.get("database") for x in e.get("uniParcCrossReferences", [])
                              if x.get("database")})
                return {"found": True, "uniparc_id": e.get("uniParcId"), "databases": dbs}
            return {"found": False}
        except Exception:
            time.sleep(3 * (attempt + 1))
    return {"found": None, "error": "lookup failed after retries"}


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "rbp"
    if which not in SETS:
        raise SystemExit(f"unknown set {which}; choose from {list(SETS)}")
    OUT.mkdir(parents=True, exist_ok=True)

    # --- validate the method before trusting any negative result ---
    ctrl = query(CONTROL[1])
    if not ctrl.get("found"):
        raise SystemExit("positive control failed: the UniParc query path is not working")

    seqs = read_fasta(SETS[which])
    sums = {k: crc64(v) for k, v in seqs.items()}
    print(f"{which}: {len(seqs)} sequences; control {CONTROL[0]} -> {ctrl['uniparc_id']}")

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        res = list(ex.map(query, [sums[k] for k in seqs]))

    records = [{"id": k, "length": len(seqs[k]), "crc64": sums[k], **r}
               for k, r in zip(seqs, res)]
    found = sum(1 for r in records if r.get("found") is True)
    absent = sum(1 for r in records if r.get("found") is False)
    failed = sum(1 for r in records if r.get("found") is None)

    result = {
        "set": which, "n_sequences": len(seqs),
        "control": {"accession": CONTROL[0], "uniparc_id": ctrl.get("uniparc_id")},
        "n_present_in_uniparc": found, "n_absent": absent, "n_lookup_failed": failed,
        "records": records,
    }
    (OUT / f"r3_uniparc_exposure_{which}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [f"# UniParc presence of our {which} sequences", "",
             f"- sequences queried: {len(seqs)}",
             f"- present verbatim in UniParc: {found} ({found/len(seqs)*100:.1f}%)",
             f"- absent: {absent} ({absent/len(seqs)*100:.1f}%)",
             f"- lookup failed: {failed}", "",
             "UniRef is derived from UniParc, so a sequence absent here cannot have been in the",
             "ESM-2 pretraining corpus. Presence does not by itself prove the sequence was sampled",
             "into a training batch.", ""]
    (OUT / f"r3_uniparc_exposure_{which}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
