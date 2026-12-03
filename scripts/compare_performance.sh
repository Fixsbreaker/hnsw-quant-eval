#!/usr/bin/env bash
# Run from any directory; source data must already be in data/sift.
# Usage: scripts/compare_performance.sh [base=100000] [queries=1000]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE="${1:-100000}"
QUERIES="${2:-1000}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$ROOT/reports/performance_$STAMP"
mkdir -p "$OUT"
if command -v cmake >/dev/null 2>&1; then
    CMAKE=(cmake)
    CTEST=(ctest)
else
    PYTHON="${PYTHON:-python3}"
    CMAKE=("$PYTHON" -m cmake)
    CTEST=("$PYTHON" -c 'import cmake; raise SystemExit(cmake.ctest())')
fi
for MODE in scalar simd; do
    SIMD=ON
    NATIVE=ON
    if [ "$MODE" = scalar ]; then SIMD=OFF; NATIVE=OFF; fi
    BUILD="$ROOT/build-$MODE"
    "${CMAKE[@]}" -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
        -DHQE_SIMD="$SIMD" -DHQE_NATIVE="$NATIVE"
    "${CMAKE[@]}" --build "$BUILD" -j "${JOBS:-4}"
    "${CTEST[@]}" --test-dir "$BUILD" --output-on-failure
    "$BUILD/distance_bench" "$ROOT" > "$OUT/kernels_$MODE.csv"
    # The same query prefix, graph seed and warmup/repeats in both builds.
    "$BUILD/sift_bench" --repo "$ROOT" --base "$BASE" --queries "$QUERIES" \
        --bf-queries "${BF_QUERIES:-100}" --threads "${THREADS:-4}" \
        --warmup 1 --repeats 3 --seed 100 --ef 10,40,80,160 --sq8 "${SQ8:-1}" \
        --csv "$OUT/sift_$MODE.csv" | tee "$OUT/sift_$MODE.txt"
done
echo "Results: $OUT"
