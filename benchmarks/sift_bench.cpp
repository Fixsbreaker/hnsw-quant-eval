// Benchmark of brute force and HNSW on a prefix of SIFT1M with the harness:
// build time, tie-aware recall@10, single-thread QPS and latency percentiles,
// multi-thread QPS, process memory. Prints the run conditions and a table,
// writes one CSV row per configuration.
//
// Usage: sift_bench --repo DIR --base N [--data DIR] [--queries N] [--bf-queries N]
//                   [--M 16] [--efc 200] [--ef 10,20,40,80,160] [--gt FILE]
//                   [--threads T] [--repeats R] [--warmup W] [--seed S] [--csv FILE]
//   --gt FILE   exact top-100 for this base; computed with brute force
//               (all cores) and saved there if the file does not exist
//   --bf-queries  queries for the brute force row (it is slow on large bases);
//               0 = same as --queries

#include <cstdio>
#include <cerrno>
#include <limits>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench_metrics.h"
#include "hqe/brute_force.h"
#include "hqe/dataset.h"
#include "hqe/hnsw.h"
#include "hqe/distance.h"
#include "bench_build_info.h"
#include "hqe/io.h"
#include "hqe/metrics.h"
#include "hqe/vector_store.h"
#include "hqe/sq8_quantizer.h"

#ifndef HQE_BENCH_FLAGS
#define HQE_BENCH_FLAGS "unknown"
#endif
#ifndef HQE_BUILD_COMMIT
#define HQE_BUILD_COMMIT "unknown"
#endif

namespace {

struct Options {
    std::string repo = ".";
    std::string data;  // default: <repo>/data/sift
    size_t base = 10000;
    size_t queries = 10000;
    size_t bf_queries = 0;
    size_t M = 16, efc = 200;
    std::vector<size_t> ef = {10, 20, 40, 80, 160};
    std::string gt;
    unsigned threads = 0;
    int repeats = 3, warmup = 1;
    uint64_t seed = 12345;
    std::string csv;
    bool sq8 = false;
};

[[noreturn]] void usage() {
    std::fprintf(stderr,
                 "usage: sift_bench --repo DIR --base N [--data DIR] [--queries N] [--bf-queries N]\n"
                 "                  [--M 16] [--efc 200] [--ef 10,20,40] [--gt FILE] [--threads T]\n"
                 "                  [--repeats R] [--warmup W] [--seed S] [--csv FILE] [--sq8 0|1]\n");
    std::exit(2);
}

std::vector<size_t> parse_list(const char* s) {
    std::vector<size_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) out.push_back(std::strtoull(item.c_str(), nullptr, 10));
    return out;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (i + 1 >= argc) usage();
        const char* v = argv[++i];
        auto num = [&]() -> unsigned long long {
            if (!*v || *v == '-') usage();
            char* end = nullptr;
            errno = 0;
            auto value = std::strtoull(v, &end, 10);
            if (errno || *end || value > std::numeric_limits<size_t>::max()) usage();
            return value;
        };
        auto small = [&]() -> unsigned {
            auto value = num();
            if (value > unsigned(std::numeric_limits<int>::max())) usage();
            return unsigned(value);
        };
        if (!std::strcmp(a, "--repo")) o.repo = v;
        else if (!std::strcmp(a, "--data")) o.data = v;
        else if (!std::strcmp(a, "--base")) o.base = num();
        else if (!std::strcmp(a, "--queries")) o.queries = num();
        else if (!std::strcmp(a, "--bf-queries")) o.bf_queries = num();
        else if (!std::strcmp(a, "--M")) o.M = num();
        else if (!std::strcmp(a, "--efc")) o.efc = num();
        else if (!std::strcmp(a, "--ef")) o.ef = parse_list(v);
        else if (!std::strcmp(a, "--gt")) o.gt = v;
        else if (!std::strcmp(a, "--threads")) o.threads = small();
        else if (!std::strcmp(a, "--repeats")) o.repeats = int(small());
        else if (!std::strcmp(a, "--warmup")) o.warmup = int(small());
        else if (!std::strcmp(a, "--seed")) o.seed = num();
        else if (!std::strcmp(a, "--csv")) o.csv = v;
        else if (!std::strcmp(a, "--sq8")) {
            if (std::strcmp(v, "0") && std::strcmp(v, "1")) usage();
            o.sq8 = !std::strcmp(v, "1");
        }
        else usage();
    }
    if (o.data.empty()) o.data = o.repo + "/data/sift";
    if (o.ef.empty() || o.repeats < 1 || o.warmup < 0 || o.queries == 0 ||
        o.M < 2 || o.efc == 0) usage();
    for (size_t ef : o.ef) if (ef == 0) usage();
    return o;
}

template <typename T>
hqe::Matrix<T> first_rows(const hqe::Matrix<T>& m, size_t rows) {
    hqe::Matrix<T> out;
    out.rows = std::min(rows, m.rows);
    out.dim = m.dim;
    out.data.assign(m.data.begin(), m.data.begin() + out.rows * out.dim);
    return out;
}

void copy_ids(const std::vector<hqe::Neighbor>& nn, int32_t* out) {
    for (size_t j = 0; j < nn.size(); ++j) out[j] = int32_t(nn[j].id);
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    hqe::bench::Config cfg;
    cfg.k = 10;
    cfg.repeats = opt.repeats;
    cfg.warmup_passes = opt.warmup;
    cfg.seed = opt.seed;
    hqe::bench::prefer_performance_cores();  // main thread runs the single-thread passes
    try {
        const auto info =
            hqe::bench::collect_run_info(opt.repo, HQE_BENCH_FLAGS, opt.seed, HQE_BUILD_COMMIT);
        hqe::bench::print_run_info(stdout, info, "# ");
        std::printf("# float_kernel: %s; int8_kernel: %s\n",
                    hqe::distance_kernel_name(), hqe::int8_kernel_name());
        const auto mem_start = hqe::bench::memory_now();

        hqe::Dataset ds = hqe::load_sift1m(opt.data, opt.base, opt.queries);
        hqe::VectorStore store = hqe::VectorStore::from_matrix(ds.base);
        ds.base = {};
        if (store.size() < 10 || ds.query.rows == 0)
            throw std::runtime_error("need at least 10 base vectors and one query");
        const hqe::Matrix<float>& queries = ds.query;
        std::printf("# base %zu, queries %zu, warmup %d, repeats %d, k %zu\n", store.size(),
                    queries.rows, cfg.warmup_passes, cfg.repeats, cfg.k);

        // Exact answers for this base, cached in a file.
        std::string gt_path = opt.gt;
        if (gt_path.empty()) gt_path = opt.data + "/gt_base" + std::to_string(store.size()) + "_k100.ivecs";
        hqe::Matrix<int32_t> gt;
        if (opt.base == 0 && opt.gt.empty() && !ds.groundtruth.empty()) {
            gt = std::move(ds.groundtruth);
            std::printf("# ground truth: full-base official answers\n");
        } else if (std::filesystem::exists(gt_path)) {
            gt = hqe::read_ivecs(gt_path, queries.rows);
            std::printf("# ground truth: %s\n", gt_path.c_str());
        } else {
            const double s = hqe::bench::time_once(
                [&] { gt = hqe::BruteForceIndex(store).search_batch(queries, 100); });
            hqe::write_ivecs(gt_path, gt);
            std::printf("# ground truth: computed in %.1f s (all cores), saved to %s\n", s,
                        gt_path.c_str());
        }
        if (gt.rows != queries.rows || gt.dim < cfg.k)
            throw std::runtime_error("ground truth does not match the queries");

        const auto mem_loaded = hqe::bench::memory_now();
        std::printf("# RSS: start %.1f MB, after loading data %.1f MB (store %.1f MB)\n",
                    mem_start.rss_bytes / 1e6, mem_loaded.rss_bytes / 1e6, store.memory_bytes() / 1e6);

        std::vector<hqe::bench::ResultRow> rows;

        // Brute force reference row, on the first bf_queries queries.
        {
            const size_t nq = opt.bf_queries ? std::min(opt.bf_queries, queries.rows) : queries.rows;
            const hqe::Matrix<float> q = first_rows(queries, nq);
            const hqe::Matrix<int32_t> g = first_rows(gt, nq);
            hqe::BruteForceIndex bf(store);
            const hqe::bench::SearchFn fn = [&](const float* x, size_t k, int32_t* out) {
                copy_ids(bf.search(x, k), out);
            };
            hqe::bench::ResultRow r;
            r.index = "bruteforce";
            r.base = store.size();
            r.queries = nq;
            hqe::Matrix<int32_t> ids;
            r.st = hqe::bench::measure_single_thread(fn, q, cfg, &ids);
            r.recall10 = hqe::recall_at_k_ties(ids, g, store, q, cfg.k);
            r.mt = hqe::bench::measure_multi_thread(fn, q, cfg, opt.threads);
            r.mem = hqe::bench::memory_now();
            rows.push_back(r);
            std::fflush(stdout);
        }

        // Optional exact scan using Dias's quantizer and the production SQ8 ADC.
        if (opt.sq8) {
            hqe::SQ8Quantizer quantizer(store.dim());
            hqe::CodeStore codes(quantizer);
            const double encode_s = hqe::bench::time_once([&] {
                const size_t nt = std::min<size_t>(100000, store.size());
                std::vector<float> training(nt * store.dim());
                for (size_t i = 0; i < nt; ++i)
                    std::copy_n(store.get(uint32_t(i)), store.dim(), training.data() + i * store.dim());
                quantizer.train(training.data(), nt);
                for (size_t i = 0; i < store.size(); ++i) codes.add(store.get(uint32_t(i)));
            });
            const size_t nq = opt.bf_queries ? std::min(opt.bf_queries, queries.rows) : queries.rows;
            const auto q = first_rows(queries, nq);
            const auto g = first_rows(gt, nq);
            const hqe::bench::SearchFn fn = [&](const float* x, size_t k, int32_t* out) {
                copy_ids(hqe::search_codes(codes, x, k), out);
            };
            hqe::bench::ResultRow r;
            r.index = "sq8_scan";
            r.base = store.size();
            r.queries = nq;
            r.build_s = encode_s;
            r.index_bytes = codes.memory_bytes() + 4 * store.dim() * sizeof(float);
            hqe::Matrix<int32_t> ids;
            r.st = hqe::bench::measure_single_thread(fn, q, cfg, &ids);
            r.recall10 = hqe::recall_at_k_ties(ids, g, store, q, cfg.k);
            r.mt = hqe::bench::measure_multi_thread(fn, q, cfg, opt.threads);
            r.mem = hqe::bench::memory_now();
            rows.push_back(r);
            std::printf("# SQ8: uint8, per-coordinate min/max, first min(base,100000) training rows; "
                        "%.1f MB codes + parameters\n", r.index_bytes / 1e6);
        }

        // HNSW: one build, then every ef.
        const auto mem_before_build = hqe::bench::memory_now();
        hqe::HnswParams params;
        params.M = opt.M;
        params.ef_construction = opt.efc;
        params.seed = opt.seed;
        hqe::HnswIndex graph(store, params);
        const double build_s = hqe::bench::time_once([&] { graph.build(); });
        const auto mem_after_build = hqe::bench::memory_now();
        std::printf("# hnsw build %.2f s, memory_bytes %.1f MB, RSS growth during build %.1f MB\n",
                    build_s, graph.memory_bytes() / 1e6,
                    (double(mem_after_build.rss_bytes) - double(mem_before_build.rss_bytes)) / 1e6);

        for (size_t ef : opt.ef) {
            const hqe::bench::SearchFn fn = [&](const float* x, size_t k, int32_t* out) {
                copy_ids(graph.search(x, k, ef), out);
            };
            hqe::bench::ResultRow r;
            r.index = "hnsw";
            r.base = store.size();
            r.queries = queries.rows;
            r.M = opt.M;
            r.ef_construction = opt.efc;
            r.ef = ef;
            r.build_s = build_s;
            r.index_bytes = graph.memory_bytes();
            hqe::Matrix<int32_t> ids;
            r.st = hqe::bench::measure_single_thread(fn, queries, cfg, &ids);
            r.recall10 = hqe::recall_at_k_ties(ids, gt, store, queries, cfg.k);
            r.mt = hqe::bench::measure_multi_thread(fn, queries, cfg, opt.threads);
            r.mem = hqe::bench::memory_now();
            rows.push_back(r);
        }

        std::printf("\n");
        hqe::bench::print_table(stdout, rows);
        std::printf("# QPS 1t / p50..p99: one thread, best of %d passes, latencies pooled over them;"
                    " QPS mt: %u threads, best of %d passes\n",
                    cfg.repeats, rows.back().mt.threads, cfg.repeats);
        std::printf("# idx MB = HnswIndex::memory_bytes(); RSS/peak = whole process after the row\n");

        if (!opt.csv.empty()) {
            std::FILE* f = std::fopen(opt.csv.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write " + opt.csv);
            hqe::bench::print_run_info(f, info, "# ");
            std::fprintf(f, "# float_kernel: %s; int8_kernel: %s\n",
                         hqe::distance_kernel_name(), hqe::int8_kernel_name());
            hqe::bench::write_csv_header(f);
            for (const auto& r : rows) hqe::bench::write_csv_row(f, r);
            std::fclose(f);
            std::printf("# csv: %s\n", opt.csv.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
