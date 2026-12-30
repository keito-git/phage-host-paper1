#!/bin/bash
# Handling editor request (2026-12-30), step 2: measure how similar our proteins are to the
# ESM-2 pretraining data.
#
# Target  : UniRef50 release 2021_04, the release ESM-2 (esm2_t33_650M_UR50D) was trained on.
# Queries : the 274 phage receptor-binding proteins and the 3880 host K-locus proteins.
# Method  : MMseqs2 at maximum sensitivity (-s 7.5), because the concern is remote homologs
#           and not identical sequences. The target is processed in chunks so that peak disk
#           stays a few GB rather than the ~25 GB a single database of 49.9M sequences needs.
#
# Usage: bash code/scripts/r4_uniref50_search.sh
# Writes: data/cache/r4_uniref_query/hits_chunk*.tsv and hits_all.tsv
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QDIR="$ROOT/data/cache/r4_uniref_query"
TARGET="$ROOT/data/external/uniref_2021_04/uniref50_2021_04_rep.fasta.gz"
WORK="$QDIR/work"
THREADS="${THREADS:-12}"
SEQS_PER_CHUNK="${SEQS_PER_CHUNK:-10000000}"
MMSEQS="${MMSEQS:-/opt/homebrew/bin/mmseqs}"
SENS="${SENS:-7.5}"
FMT="query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue,bits"

[ -f "$TARGET" ] || { echo "missing target: $TARGET" >&2; exit 1; }
[ -f "$QDIR/query.fasta" ] || { echo "run r4_build_query_fasta.py first" >&2; exit 1; }
mkdir -p "$WORK"

echo "START $(date '+%F %T')  threads=$THREADS  sens=$SENS  chunk=$SEQS_PER_CHUNK seqs"

# Split the gzipped target into chunks without ever holding the whole FASTA on disk.
if [ ! -f "$WORK/.split_done" ]; then
  echo "splitting target ..."
  gzip -dc "$TARGET" | awk -v n="$SEQS_PER_CHUNK" -v dir="$WORK" '
    /^>/ { if (c % n == 0) { if (out) close(out); out = sprintf("%s/chunk%02d.fasta", dir, int(c/n)) } c++ }
    { print > out }
    END { printf "%d\n", c > (dir "/.n_target_seqs") }'
  touch "$WORK/.split_done"
fi
echo "target sequences: $(cat "$WORK/.n_target_seqs")"

for chunk in "$WORK"/chunk*.fasta; do
  tag="$(basename "$chunk" .fasta)"
  hits="$QDIR/hits_${tag}.tsv"
  if [ -s "$hits" ]; then echo "skip $tag (already done)"; continue; fi
  echo "$(date '+%T') searching $tag ($(du -h "$chunk" | cut -f1))"
  "$MMSEQS" easy-search "$QDIR/query.fasta" "$chunk" "$hits" "$WORK/tmp_$tag" \
    --format-output "$FMT" -s "$SENS" --max-seqs 1000 -e 1e-3 \
    --threads "$THREADS" --remove-tmp-files 1 -v 1
  rm -f "$chunk"                      # chunk is reconstructible from the target archive
  echo "$(date '+%T') $tag done: $(wc -l < "$hits") hits"
done

cat "$QDIR"/hits_chunk*.tsv > "$QDIR/hits_all.tsv"
echo "TOTAL hits: $(wc -l < "$QDIR/hits_all.tsv")"
echo "END $(date '+%F %T')"
