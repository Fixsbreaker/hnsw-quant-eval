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
heuristic (algorithm 4 of the paper). Distances are the scalar L2 for now.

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

## Compression layer (SQ8)

`hqe/quantizer.h` defines `Quantizer`, `DistanceComputer`, `CodeStore` and
`search_codes` (exact scan over compressed codes). `FlatQuantizer` is the
float32 baseline in the same interface, `SQ8Quantizer` is 8-bit scalar
quantization (min/max or quantile bounds, distance computed on codes).

```bash
./build/test_quantizer && ./build/test_sq8
# accuracy loss of SQ8 on exact search
./build/sq8_eval --base data/sift/sift_base.fvecs --nbase 10000 \
    --query data/sift/sift_query.fvecs --gt data/sift/gt_base10000_k100.ivecs
# --bounds minmax|quantile|both|fixed --range 0:255, --save-gt FILE
```

MS MARCO text embeddings (bge-base-en-v1.5, 768d) are produced by
`scripts/msmarco/` (see `requirements.txt` there); `check_fvecs` validates the
output files.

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
  quantizer.h     compression interface, CodeStore, search_codes
  flat_quantizer.h  float32 baseline quantizer
  sq8_quantizer.h   8-bit scalar quantization
src/           implementation
tools/         command line programs (sift_info, bf_eval, graph_eval, sq8_eval, check_fvecs)
tests/         unit tests (ctest)
scripts/       dataset download, parameter sweep
reports/       saved outputs of the measurements
```
