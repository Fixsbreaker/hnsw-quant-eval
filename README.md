# hnsw-quant-eval

Vector search based on HNSW and Product Quantization, with an evaluation
on SIFT1M and text embeddings (AI/RAG use case).

## Build

Requirements: C++17 compiler, CMake 3.16+.

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build
```

## SIFT1M

```bash
pip install h5py numpy
./scripts/download_sift1m.sh          # downloads into data/sift
./build/sift_info data/sift           # sizes, memory, load time
```

By default the data comes from the ann-benchmarks mirror (HDF5, 525 MB) and is
converted to fvecs/ivecs by `scripts/hdf5_to_vecs.py`. `SOURCE=ftp` uses the
original TEXMEX archive, which is usually very slow.

## Exact search and recall

```bash
# full base: compares brute force with the official ground truth
./build/bf_eval --base 0 --queries 1000

# 10k subset: computes exact top-100 and saves data/sift/gt_base10000_k100.ivecs
./build/bf_eval --base 10000

# check any result file against that ground truth
./build/bf_eval --base 10000 --gt data/sift/gt_base10000_k100.ivecs
```

The saved file is the reference answer for evaluating the graph index on 10k vectors.

### Results (Apple M1 Pro, 10 threads, scalar L2)

| Base | Queries | k | Time | Queries/s | recall@1 | recall@10 | recall@100 |
|---|---|---|---|---|---|---|---|
| 1 000 000 | 1 000 | 100 | 9.2 s | 109 | 0.9950 / 1.0000 | 0.9991 / 1.0000 | 0.9999 / 1.0000 |
| 10 000 | 10 000 | 100 | 1.1 s | 9 380 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |

Each cell is recall by id / recall with ties. SIFT coordinates are integers, so
some vectors are at exactly the same distance from a query and the official
ground truth may pick a different id than ours. Recall by id counts that as a
miss. Recall with ties (`recall_at_k_ties`, same rule as ann-benchmarks) counts
a returned vector as a hit when it is not farther than the k-th true neighbour,
and on the full base it is 1.0, so brute force is exact.

## Graph index (HNSW)

Own implementation of HNSW (Malkov & Yashunin): layers with random levels
(P(level >= l) = M^-l), greedy descent on the upper layers, search with a
candidate list of size `ef` on the bottom layer, and the neighbour selection
heuristic (algorithm 4 of the paper). Distances use the selected float32 SIMD L2 kernel (or the scalar fallback).

```bash
# build on the first 10k / 100k SIFT vectors and measure recall for several ef
./build/graph_eval --base 10000
./build/graph_eval --base 100000 --M 16 --efc 200 --ef 10,20,40,80,160

# simple neighbour selection (keep the M closest) for comparison
./build/graph_eval --base 100000 --heuristic 0

# grid over M and efConstruction, one CSV
./scripts/sweep_graph.sh 100000
```

For a subset of the base the exact answers come from
`data/sift/gt_base<N>_k100.ivecs` (made by `bf_eval --base N`). Recall is the
tie-aware recall@10. Every number below comes from the files in `reports/`.

### Results (Apple M1 Pro, 1 thread, M = 16, efConstruction = 200, 10 000 queries)

| Version | Base | Reachable nodes | recall@10, ef = 40 | recall@10, ef = 80 | recall@10, ef = 320 |
|---|---|---|---|---|---|
| One layer, simple selection | 10 000 | 100% | 0.9261 | 0.9758 | 0.9996 |
| Layers, simple selection | 10 000 | 100% | 0.9723 | 0.9850 | 0.9886 |
| Layers, heuristic | 10 000 | 100% | 0.9923 | 0.9988 | 1.0000 |
| Layers, simple selection | 100 000 | 45.7% | 0.9364 | 0.9751 | 0.9949 |
| Layers, heuristic | 100 000 | 100% | 0.9709 | 0.9934 | 0.9999 |

Keeping only the M closest neighbours breaks the graph on clustered data such
as SIFT: on 100k vectors less than half of the bottom layer is reachable from
the entry point, and on 10k recall stops near 0.989 however large `ef` is. The
heuristic keeps the graph connected and fixes both.

### Parameters (100 000 vectors, heuristic, `scripts/sweep_graph.sh`)

| M | efConstruction | Build, s | Links, MB | recall@10, ef = 40 | recall@10, ef = 80 | Smallest ef with recall@10 >= 0.99 |
|---|---|---|---|---|---|---|
| 8 | 100 | 15.8 | 9.8 | 0.9109 | 0.9666 | 320 |
| 8 | 200 | 27.7 | 9.8 | 0.9174 | 0.9713 | 160 |
| 8 | 400 | 47.2 | 9.8 | 0.9183 | 0.9719 | 160 |
| 16 | 100 | 24.0 | 16.2 | 0.9613 | 0.9880 | 160 |
| 16 | 200 | 42.8 | 16.2 | 0.9709 | 0.9934 | 80 |
| 16 | 400 | 73.6 | 16.2 | 0.9728 | 0.9940 | 80 |
| 32 | 100 | 30.7 | 28.9 | 0.9739 | 0.9938 | 80 |
| 32 | 200 | 51.3 | 28.9 | 0.9831 | 0.9969 | 80 |
| 32 | 400 | 90.5 | 28.9 | 0.9868 | 0.9979 | 80 |

M = 16, efConstruction = 200 is the default: going to efConstruction = 400
almost does not change recall but doubles the build time, and M = 32 costs
1.8x the link memory. Build times and queries/s of this sweep were measured
while other jobs were running on the machine, so they are rough; recall and
distance counts do not depend on load.

Files: `reports/week4_single_layer_10k.txt`, `reports/week5_hnsw_{10k,100k}.txt`,
`reports/week6_heuristic_{10k,100k}.txt`, `reports/week6_sweep_100k.txt`,
`reports/sweep_M_efc_100000.csv` and the CSV next to each.

## Performance and SQ8

The float32 L2/inner-product kernels and benchmark harness from `Syrym.zip`
(weeks 3-6) are integrated. `Dias 2.zip` supplies the SQ8 quantizer/interface.
SQ8 uses **uint8 codes, individual scales per coordinate and an unquantized
float query**. Its `DistanceComputer` now calls the SIMD ADC kernel directly.
The HNSW index still stores float32; compressed HNSW integration is a later task.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure
./build/distance_bench . > reports/kernels.csv
./build/sift_bench --repo . --base 100000 --queries 1000 --bf-queries 100 \
  --threads 4 --warmup 1 --repeats 3 --seed 100 --ef 10,40,80,160 --sq8 1 \
  --csv reports/sift100k.csv
# Full million, official ground truth (SQ8 scan is optional and expensive):
./build/sift_bench --repo . --base 0 --queries 1000 --bf-queries 100 \
  --threads 4 --seed 100 --ef 10,40,80,160 --csv reports/sift1m.csv
# Build, test and compare scalar/SIMD sequentially; needs data/sift:
./scripts/compare_performance.sh 100000 1000
```

Options:

- `HQE_NATIVE=ON` (default): compile distance kernels for this build machine.
  A resulting binary may require its instruction set. Disable for portable
  builds, or pass explicit target flags on x86 to select AVX2/FMA.
- `HQE_SIMD=OFF`: use ordinary compiler loops; useful as the comparison build.
  Auto-vectorization by the compiler is still allowed. No global fast-math.
- `HQE_BUILD_BENCHMARKS=OFF`: omit the macOS/Linux harness.

Float32 supports NEON, AVX2/FMA, AVX-512F and scalar. Signed integer kernels
support NEON, AVX2 and scalar, with int64 results and blockwise widening.
SQ8 ADC supports NEON, AVX2/FMA and scalar. It respects per-coordinate scales;
a raw integer dot product or unweighted L2 cannot substitute for this formula.
Public contracts are in `include/hqe/distance.h`. Input arrays may be unaligned,
any dimension including zero is supported. Quantizers/stores require positive
dimensions and must remain trained and unchanged while their codes are used.

The harness text logs record machine/compiler, flags, source fingerprint, seeds,
warmup/repeats, QPS, p50/p95/p99, graph build time and memory. Multi-thread throughput
is measured separately. CSV metadata lines start with `#`; for pandas use
`read_csv(path, comment="#")`. Process RSS/peak includes data and temporary
allocations; it is not the index size. HNSW `index_bytes` counts graph links,
SQ8 counts code payload plus four parameter arrays, and float vector memory
is reported separately in the text log.

Microbenchmarks use synthetic data, one warmup and seven repeats; their
primary statistic is median ns/distance. 64 KiB/16 MiB budgets are per
representation, so float and byte rows do not use the same vector count.
Search timings use three repeats and report both best and median QPS;
latencies pool all timed passes. A 100-query scan is a quick validation,
not enough for final p99 estimates. Compare search speed only at matched recall.

If CMake is missing, install it in an environment (`python3 -m pip install
cmake`); the comparison script can use `PYTHON=/path/to/environment/bin/python`.
CMake binaries/tests can also be invoked through that environment. Dataset
conversion additionally needs `h5py` and `numpy`.

See `reports/syrym_progress_2026-12-03.md` for the comparison against the weekly
plan and the actual validation results. Historical results earlier in this
README remain the supplied M1 Pro scalar measurements.

## Layout

```
include/hqe/   public headers
  io.h            fvecs / ivecs / bvecs readers and writers
  dataset.h       SIFT1M loader
  vector_store.h  aligned in-memory vector storage
  distance.h      distance functions
  brute_force.h   exact k-NN search
  metrics.h       recall@k
  hnsw.h          HNSW graph index
src/           implementation
tools/         command line programs (sift_info, bf_eval, graph_eval, sq8_eval)
benchmarks/    reproducible kernel and SIFT search measurements
tests/         unit tests (ctest)
scripts/       dataset download, parameter sweep
reports/       saved outputs of the measurements
```
