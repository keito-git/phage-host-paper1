"""Reviewer request 1, part 2: when did our sequences first enter UniParc?

ESM-2 was pretrained on UniRef50 release 2021_04, published 2021-09-29. A sequence that first
entered UniParc after that date cannot have been in the pretraining corpus, whatever its identity
to anything. For every sequence that r3_uniparc_exposure.py found, we therefore fetch the UniParc
entry and read oldestCrossRefCreated. Sequences whose lookup failed earlier are retried here.

Usage: python3 -I code/scripts/r3_uniparc_dates.py
Writes: reports/revision_jbcb_2027/r3_uniparc_exposure_rbp_dated.{json,md}
"""
from __future__ import annotations

import io
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "revision_jbcb_2027"
SRC = OUT / "r3_uniparc_exposure_rbp.json"
CUTOFF = "2021-09-29"  # UniProt release 2021_04, the corpus ESM-2 was trained on
WORKERS = 4


def curl_json(url: str, tries: int = 4):
    for a in range(tries):
        try:
            r = subprocess.run(["curl", "-sS", "--max-time", "60", url],
                               capture_output=True, text=True, timeout=90)
            return json.loads(r.stdout)
        except Exception:
            time.sleep(3 * (a + 1))
    return None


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


def entry(uid: str) -> dict:
    d = curl_json(f"https://rest.uniprot.org/uniparc/{uid}.json")
    if d is None:
        return {"uniparc_id": uid, "error": "fetch failed"}
    xr = d.get("uniParcCrossReferences", [])
    kb = [x for x in xr if "UniProtKB" in str(x.get("database"))]
    return {
        "uniparc_id": uid,
        "oldest_created": d.get("oldestCrossRefCreated"),
        "in_uniprotkb": bool(kb),
        "uniprotkb_created": min([x.get("created") for x in kb if x.get("created")], default=None),
        "n_crossrefs": len(xr),
    }


def retry_checksum(cs: str) -> dict:
    d = curl_json(f"https://rest.uniprot.org/uniparc/search?query=checksum:{cs}&format=json&size=1")
    if d is None:
        return {"found": None}
    hits = d.get("results", [])
    return {"found": True, "uniparc_id": hits[0].get("uniParcId")} if hits else {"found": False}


def main() -> None:
    src = json.load(io.open(SRC, encoding="utf-8"))
    recs = {r["id"]: dict(r) for r in src["records"]}

    # --- retry the sequences whose lookup failed ---
    pending = [k for k, r in recs.items() if r.get("found") is None]
    if pending:
        print(f"retrying {len(pending)} failed lookups")
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for k, r in zip(pending, ex.map(retry_checksum, [recs[k]["crc64"] for k in pending])):
                recs[k].update(r)

    # --- fetch dates for everything present in UniParc ---
    have = [k for k, r in recs.items() if r.get("found") is True and r.get("uniparc_id")]
    print(f"fetching entry dates for {len(have)} sequences")
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for k, e in zip(have, ex.map(entry, [recs[k]["uniparc_id"] for k in have])):
            recs[k].update(e)

    # --- classify ---
    for r in recs.values():
        if r.get("found") is None:
            r["exposure"] = "unknown"
        elif r.get("found") is False:
            r["exposure"] = "absent_from_uniparc"
        else:
            oc = r.get("oldest_created")
            if oc is None:
                r["exposure"] = "present_date_unknown"
            elif oc > CUTOFF:
                r["exposure"] = "present_but_after_cutoff"
            else:
                r["exposure"] = "present_before_cutoff"

    from collections import Counter
    counts = Counter(r["exposure"] for r in recs.values())
    n = len(recs)
    could = counts["present_before_cutoff"] + counts["present_date_unknown"]

    result = {"n_sequences": n, "cutoff": CUTOFF,
              "counts": dict(counts),
              "n_could_have_been_seen": could,
              "records": list(recs.values())}
    (OUT / "r3_uniparc_exposure_rbp_dated.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [f"# Could our receptor-binding proteins have been in the ESM-2 pretraining corpus?", "",
             f"ESM-2 was pretrained on UniRef50 release 2021_04 ({CUTOFF}). UniRef is derived from",
             "UniParc, so a sequence that is absent from UniParc, or that entered it after that",
             "release, cannot have been in the pretraining corpus.", "",
             f"- sequences examined: {n}"]
    for k in ["absent_from_uniparc", "present_but_after_cutoff", "present_before_cutoff",
              "present_date_unknown", "unknown"]:
        if counts.get(k):
            lines.append(f"- {k.replace('_',' ')}: {counts[k]} ({counts[k]/n*100:.1f}%)")
    lines += ["", f"**At most {could} of {n} ({could/n*100:.1f}%) could have been seen during "
                  f"pretraining.**", ""]
    (OUT / "r3_uniparc_exposure_rbp_dated.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
