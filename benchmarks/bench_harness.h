#pragma once

// Small benchmark harness for search indexes.
//   - records the run conditions (machine, OS, CPU, cores, compiler, flags,
//     repo commit, seed) so every result file says where it came from;
//   - fixed seeds: the query order is a fixed permutation from Config::seed;
//   - warmup passes before anything is timed, then several timed repeats;
//   - index-agnostic: the index is given as a search callable, so brute force,
//     HNSW and later PQ/SQ indexes are measured by the same code.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "hqe/io.h"

namespace hqe {
namespace bench {

// Writes the k nearest ids of query q into out_ids (k slots, -1 when fewer found).
// Must be safe to call from several threads at once for the multi-thread runs.
using SearchFn = std::function<void(const float* q, size_t k, int32_t* out_ids)>;

struct RunInfo {
    std::string date_utc;
    std::string machine;   // uname -m of the running process (x86_64 under Rosetta)
    std::string os;
    std::string cpu;
    bool translated = false;  // running under Rosetta 2
    unsigned logical_cores = 0;
    unsigned perf_cores = 0;   // Apple: performance cores, 0 if unknown
    unsigned eff_cores = 0;    // Apple: efficiency cores, 0 if unknown
    uint64_t memory_bytes = 0;
    std::string compiler;
    std::string flags;
    std::string repo_commit;        // HEAD of the repo when the benchmark starts
    std::string repo_commit_build;  // HEAD when libhqe/the binary was built (from build script)
    uint64_t seed = 0;
    double load_avg[3] = {0, 0, 0};  // 1/5/15 min at start: other programs compete for cores
};

// Collects RunInfo. flags is what the binary was compiled with and
// build_commit the repo HEAD at build time (pass the HQE_BENCH_FLAGS and
// HQE_BUILD_COMMIT macros from the build script). The run-time commit is read
// from repo_dir/.git without running git; "unknown" if it cannot be found.
// Neither shows uncommitted edits in the repo working tree.
RunInfo collect_run_info(const std::string& repo_dir, const std::string& flags, uint64_t seed,
                         const std::string& build_commit = "unknown");

// Prints RunInfo as "key: value" lines, each line starting with prefix.
void print_run_info(std::FILE* out, const RunInfo& info, const char* prefix = "");

// Reads the commit hash of HEAD from repo_dir/.git (loose ref or packed-refs).
std::string read_git_commit(const std::string& repo_dir);

// Asks the OS to run the calling thread on fast cores. macOS has no thread
// pinning; QOS_CLASS_USER_INTERACTIVE makes the scheduler prefer performance
// cores, but it is only a hint. No-op on other systems.
void prefer_performance_cores();

struct Config {
    size_t k = 10;
    int warmup_passes = 1;  // untimed passes over all queries before timing
    int repeats = 3;        // timed passes
    uint64_t seed = 12345;  // query order
    bool shuffle = true;    // false: queries in file order
    bool high_qos = true;   // call prefer_performance_cores() in worker threads
};

// Fixed permutation of 0..n-1 from seed (identity when shuffle is false).
void validate(const Matrix<float>& queries, const Config& cfg);

std::vector<uint32_t> query_order(size_t n, const Config& cfg);

struct PassTimes {
    std::vector<double> seconds;  // one entry per timed repeat
    double best() const;
    double median() const;
};

// Runs warmup passes, then cfg.repeats timed passes over all queries on the
// calling thread. If ids is not null it receives the answers of the last pass
// (queries.rows x k, in the original query order).
PassTimes time_passes(const SearchFn& search, const Matrix<float>& queries, const Config& cfg,
                      Matrix<int32_t>* ids = nullptr);

// Wall time of one call of f, in seconds (for index build time).
template <typename F>
double time_once(F&& f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace bench
}  // namespace hqe
