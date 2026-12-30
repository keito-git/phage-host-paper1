#!/usr/bin/env bash
# Reviewer request 1 (JBCB-1608): identity of our proteins to the ESM-2 pretraining corpus.
#
# ESM-2 was pretrained on UniRef50 clusters with a UniRef90 member substituted per batch.
# The archived 2021_04 release is distributed only as a single 169 GB bundle, so we search the
# current UniRef50, which is a superset of the 2021 corpus. Low identity against the current
# release therefore implies low identity against what ESM-2 actually saw. Identity to a UniRef50
# representative also underestimates identity to the nearest UniRef90 member the model sampled.
# Both caveats are stated in the manuscript.
#
# Run only after data/external/uniref50/uniref50.fasta.gz has finished downloading.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXT="$ROOT/data/external/uniref50"
OUT="$ROOT/reports/revision_jbcb_2027"
TMP="$EXT/mmseqs_tmp"
THREADS="${THREADS:-4}"          # the shared container caps usable parallelism
SENS="${SENS:-7.5}"              # sensitive search: we must not miss a close homolog

mkdir -p "$OUT" "$TMP"

# --- guard: the download must be complete ---------------------------------
EXPECTED=9182717121
ACTUAL=$(wc -c < "$EXT/uniref50.fasta.gz" | tr -d ' ')
if [ "$ACTUAL" -ne "$EXPECTED" ]; then
  echo "UniRef50 download incomplete: $ACTUAL / $EXPECTED bytes. Aborting." >&2
  exit 1
fi
if ! gzip -t "$EXT/uniref50.fasta.gz"; then
  echo "UniRef50 archive failed its integrity check. Aborting." >&2
  exit 1
fi

# --- free space check -----------------------------------------------------
FREE_GB=$(df -g "$EXT" | awk 'NR==2{print $4}')
if [ "$FREE_GB" -lt 90 ]; then
  echo "Only ${FREE_GB} GB free; the target database needs roughly 70 GB. Aborting." >&2
  exit 1
fi

# --- build the target database -------------------------------------------
if [ ! -e "$EXT/uniref50_db.dbtype" ]; then
  echo "[1/3] createdb"
  mmseqs createdb "$EXT/uniref50.fasta.gz" "$EXT/uniref50_db" --dbtype 1
fi

# --- search both query sets ----------------------------------------------
search_one () {
  local name="$1" qfasta="$2"
  if [ -s "$OUT/${name}_vs_uniref50.m8" ]; then
    echo "[skip] $name already searched"; return
  fi
  echo "[2/3] search: $name ($(grep -c '^>' "$qfasta") queries)"
  mmseqs createdb "$qfasta" "$TMP/${name}_q" --dbtype 1
  mmseqs search "$TMP/${name}_q" "$EXT/uniref50_db" "$TMP/${name}_res" "$TMP/${name}_wk" \
    -s "$SENS" --max-seqs 500 --threads "$THREADS" -e 1e-3
  mmseqs convertalis "$TMP/${name}_q" "$EXT/uniref50_db" "$TMP/${name}_res" \
    "$OUT/${name}_vs_uniref50.m8" --threads "$THREADS" \
    --format-output "query,target,pident,alnlen,qlen,tlen,qcov,tcov,evalue,bits"
}

search_one rbp        "$ROOT/data/cache/mmseqs_cluster/input.fasta"
search_one host_kloci "$ROOT/data/cache/locibase_host_proteins.faa"

# --- per-query maximum identity ------------------------------------------
echo "[3/3] reducing to the best hit per query"
for name in rbp host_kloci; do
  awk -F'\t' 'BEGIN{OFS="\t"; print "query","max_pident","qcov","target","evalue"}
       {if ($3 > m[$1]) {m[$1]=$3; c[$1]=$7; t[$1]=$2; e[$1]=$9}}
       END{for (q in m) print q, m[q], c[q], t[q], e[q]}' \
    "$OUT/${name}_vs_uniref50.m8" > "$OUT/${name}_max_identity.tsv"
  echo "  $name: $(( $(wc -l < "$OUT/${name}_max_identity.tsv") - 1 )) queries with a hit"
done
echo "Done. Next: python3 code/scripts/r3_exposure_stratified_eval.py"
