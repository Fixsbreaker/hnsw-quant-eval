#!/usr/bin/env bash
# Builds the graph for every M x efConstruction pair and writes one CSV.
# Usage: scripts/sweep_graph.sh [base] [out.csv]
#   base  number of SIFT base vectors (default 100000)
set -euo pipefail
cd "$(dirname "$0")/.."

BASE="${1:-100000}"
OUT="${2:-reports/sweep_M_efc_${BASE}.csv}"
EF="10,20,40,80,160,320"
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT

mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
for M in 8 16 32; do
    for EFC in 100 200 400; do
        echo "== M=$M efConstruction=$EFC"
        ./build/graph_eval --base "$BASE" --queries 10000 --M "$M" --efc "$EFC" --ef "$EF" --csv "$TMP"
        if [ -f "$OUT" ]; then tail -n +2 "$TMP" >> "$OUT"; else cp "$TMP" "$OUT"; fi
    done
done
echo "saved $OUT"
