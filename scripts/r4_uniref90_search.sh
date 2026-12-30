#!/bin/bash
# Second exposure pass: search the query proteins against UniRef90 release 2021_04.
#
# ESM-2 replaced every sampled UniRef50 sequence with a sequence drawn uniformly from the
# corresponding UniRef90 cluster, so UniRef90 is the set of sequences the model could read.
#
# UniRef90 2021_04 holds about 144M clusters, so the decompressed FASTA is roughly 40 GB and
# does not fit on this disk beside the compressed corpus. The target is therefore written one
# chunk at a time and each chunk is searched and deleted before the next is written, which
# caps peak disk at a single chunk. awk drives the loop because its system() call blocks.
#
# A chunk that has already been searched carries a .done marker and is skipped on a
# rerun, so an interrupted run resumes instead of starting over.
#
# Usage: bash code/scripts/r4_uniref90_search.sh
# Writes: data/cache/r4_uniref90_query/hits_chunk*.tsv and hits_all.tsv
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QDIR="$ROOT/data/cache/r4_uniref_query"
ODIR="$ROOT/data/cache/r4_uniref90_query"
TARGET="$ROOT/data/external/uniref_2021_04/uniref90_2021_04_rep.fasta.gz"
WORK="$ODIR/work"
THREADS="${THREADS:-12}"
SEQS_PER_CHUNK="${SEQS_PER_CHUNK:-10000000}"
MMSEQS="${MMSEQS:-/opt/homebrew/bin/mmseqs}"
SENS="${SENS:-7.5}"
FMT="query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue,bits"

[ -f "$TARGET" ] || { echo "missing target: $TARGET" >&2; exit 1; }
[ -f "$QDIR/query.fasta" ] || { echo "missing query set" >&2; exit 1; }
mkdir -p "$WORK"

echo "START $(date '+%F %T')  threads=$THREADS  sens=$SENS  chunk=$SEQS_PER_CHUNK seqs"

# Write one chunk, search it, delete it, then carry on with the next. A chunk whose hits file
# already exists is skipped without being written, so the script resumes where it stopped.
gzip -dc "$TARGET" | gawk \
  -v n="$SEQS_PER_CHUNK" -v dir="$WORK" -v odir="$ODIR" -v q="$QDIR/query.fasta" \
  -v mmseqs="$MMSEQS" -v fmt="$FMT" -v sens="$SENS" -v threads="$THREADS" '
function done_marker(idx) { return sprintf("%s/.done_chunk%02d", dir, idx) }
function run_chunk(idx,   tag, chunk, hits, cmd, rc, mark) {
    tag = sprintf("chunk%02d", idx)
    chunk = sprintf("%s/%s.fasta", dir, idx)
    hits  = sprintf("%s/hits_%s.tsv", odir, tag)
    mark  = done_marker(idx)
    close(chunk)
    if ((getline line < mark) >= 0) {        # marker exists: this chunk is already searched
        close(mark)
        system("rm -f " chunk)
        printf("%s skip %s (already searched)\n", strftime("%T"), tag) > "/dev/stderr"
        return
    }
    close(mark)
    cmd = sprintf("%s easy-search %s %s %s %s/tmp_%s --format-output %s -s %s " \
                  "--max-seqs 1000 -e 1e-3 --threads %s --remove-tmp-files 1 -v 1",
                  mmseqs, q, chunk, hits, dir, tag, fmt, sens, threads)
    printf("%s searching %s\n", strftime("%T"), tag) > "/dev/stderr"
    rc = system(cmd)
    if (rc != 0) { printf("SEARCH FAILED on %s (rc=%d)\n", tag, rc) > "/dev/stderr"; exit 1 }
    system("rm -f " chunk "; rm -rf " dir "/tmp_" tag "; touch " mark)
    printf("%s %s done\n", strftime("%T"), tag) > "/dev/stderr"
}
/^>/ {
    if (c % n == 0) {
        if (c > 0) run_chunk(idx)
        idx = int(c / n)
        out = sprintf("%s/%d.fasta", dir, idx)
    }
    c++
}
{ print > out }
END {
    if (c > 0) run_chunk(idx)
    printf("target sequences: %d\n", c) > "/dev/stderr"
}'

cat "$ODIR"/hits_chunk*.tsv > "$ODIR/hits_all.tsv"
echo "TOTAL hits: $(wc -l < "$ODIR/hits_all.tsv")"
echo "END $(date '+%F %T')"
