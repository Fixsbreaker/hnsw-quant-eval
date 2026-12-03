#pragma once

// Metrics on top of the week 5 harness: single-thread QPS with per-query
// latency percentiles, multi-thread QPS, process memory, and result rows
// written as CSV and as a text table.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "bench_harness.h"

namespace hqe {
namespace bench {

struct SingleThreadStats {
    double qps_best = 0;    // queries / best pass time
    double qps_median = 0;  // queries / median pass time
    // Per-query latency in microseconds, pooled over all timed repeats.
    double p50_us = 0, p95_us = 0, p99_us = 0, mean_us = 0, max_us = 0;
};

// Warmup, then cfg.repeats timed passes on the calling thread; every query is
// timed separately (two clock reads per query, ~tens of ns, much less than one
// search). ids receives the answers of the last pass if not null.
SingleThreadStats measure_single_thread(const SearchFn& search, const Matrix<float>& queries,
                                        const Config& cfg, Matrix<int32_t>* ids = nullptr);

struct MultiThreadStats {
    unsigned threads = 0;
    double qps_best = 0;
    double qps_median = 0;
};

// threads workers take queries from a shared counter (in the fixed order of
// query_order) until all are done; one pass = all queries. Warmup and repeats
// as in cfg. threads = 0 uses std::thread::hardware_concurrency().
MultiThreadStats measure_multi_thread(const SearchFn& search, const Matrix<float>& queries,
                                      const Config& cfg, unsigned threads = 0);

// Nearest-rank percentile (p in 0..100) of an unsorted sample.
double percentile(std::vector<double> v, double p);

struct MemInfo {
    uint64_t rss_bytes = 0;       // resident set now (macOS: task_info, Linux: VmRSS)
    uint64_t peak_rss_bytes = 0;  // max resident set so far (getrusage ru_maxrss, converted to bytes)
    uint64_t footprint_bytes = 0; // macOS phys_footprint (what Activity Monitor shows), 0 elsewhere
};

MemInfo memory_now();

// One line of the result table.
struct ResultRow {
    std::string index;   // "bruteforce", "hnsw"
    size_t base = 0;     // vectors in the index
    size_t queries = 0;  // queries used for this row
    size_t M = 0, ef_construction = 0, ef = 0;  // 0 where not applicable
    double build_s = 0;
    double recall10 = 0;  // tie-aware
    SingleThreadStats st;
    MultiThreadStats mt;
    uint64_t index_bytes = 0;  // memory_bytes() of the index (links), 0 for brute force
    MemInfo mem;               // process memory after this row
};

void write_csv_header(std::FILE* f);
void write_csv_row(std::FILE* f, const ResultRow& r);
void print_table(std::FILE* f, const std::vector<ResultRow>& rows);

}  // namespace bench
}  // namespace hqe
