// Adapted from Dias 2.zip, week 4.
// Accuracy loss of SQ8 on exact search (no graph).
//
// Encodes the base with SQ8Quantizer, runs search_codes over the codes for every
// query and compares with the exact float32 answers: recall@1/@10/@100 by id and
// tie-aware (distances recomputed in float32), reconstruction error, memory, time.
//
// Usage: sq8_eval --base FILE --query FILE [--gt FILE] [--save-gt FILE]
//                 [--nbase N] [--nq N]
//                 [--k K] [--threads T] [--bounds minmax|quantile|both]
//                 [--q Q] [--train N] [--range LO:HI]
//   --bounds     minmax, quantile, both (default) or fixed;
//                fixed uses the same range LO:HI for every dimension (--range,
//                default 0:255, e.g. the known value range of SIFT)
//   --gt FILE    exact top-k ids for these queries (ivecs); without it the exact
//                answers are computed here with BruteForceIndex
//   --save-gt F  write the exact float32 top-k ids to F (ivecs)
//   --nbase 0    whole file (default), --nq 0 all queries (default)
//   --q          quantile for the quantile bounds (default 0.001 = 0.1%/99.9%)
//   --train N    train bounds on the first N base vectors (default 100000)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <vector>

#include "hqe/sq8_quantizer.h"
#include "hqe/brute_force.h"
#include "hqe/io.h"
#include "hqe/metrics.h"
#include "hqe/vector_store.h"

namespace {

struct Options {
    std::string base, query, gt, save_gt;
    size_t nbase = 0, nq = 0, k = 100, train = 100000;
    unsigned threads = 0;
    std::string bounds = "both";
    double q = 0.001;
    float range_lo = 0, range_hi = 255;
};

[[noreturn]] void usage() {
    std::fprintf(stderr,
                 "usage: sq8_eval --base FILE --query FILE [--gt FILE] [--nbase N] [--nq N]\n"
                 "                [--k K] [--threads T] [--bounds minmax|quantile|both]\n"
                 "                [--q Q] [--train N] [--range LO:HI] [--save-gt FILE]\n");
    std::exit(2);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (i + 1 >= argc) usage();
        const char* v = argv[++i];
        if (!std::strcmp(a, "--base")) o.base = v;
        else if (!std::strcmp(a, "--query")) o.query = v;
        else if (!std::strcmp(a, "--gt")) o.gt = v;
        else if (!std::strcmp(a, "--save-gt")) o.save_gt = v;
        else if (!std::strcmp(a, "--nbase")) o.nbase = std::strtoull(v, nullptr, 10);
        else if (!std::strcmp(a, "--nq")) o.nq = std::strtoull(v, nullptr, 10);
        else if (!std::strcmp(a, "--k")) o.k = std::strtoull(v, nullptr, 10);
        else if (!std::strcmp(a, "--threads")) o.threads = unsigned(std::strtoul(v, nullptr, 10));
        else if (!std::strcmp(a, "--bounds")) o.bounds = v;
        else if (!std::strcmp(a, "--q")) o.q = std::strtod(v, nullptr);
        else if (!std::strcmp(a, "--train")) o.train = std::strtoull(v, nullptr, 10);
        else if (!std::strcmp(a, "--range")) {
            char* end = nullptr;
            o.range_lo = std::strtof(v, &end);
            if (*end != ':') usage();
            o.range_hi = std::strtof(end + 1, nullptr);
        } else usage();
    }
    if (o.base.empty() || o.query.empty() || o.k == 0) usage();
    if (o.bounds != "minmax" && o.bounds != "quantile" && o.bounds != "both" &&
        o.bounds != "fixed")
        usage();
    return o;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// search_codes for every query, queries split between threads.
hqe::Matrix<int32_t> search_all(const hqe::CodeStore& codes, const hqe::Matrix<float>& queries,
                                size_t k, unsigned threads) {
    hqe::Matrix<int32_t> out;
    out.rows = queries.rows;
    out.dim = k;
    out.data.assign(out.rows * k, -1);
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    threads = unsigned(std::min<size_t>(threads, std::max<size_t>(1, queries.rows)));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            for (size_t q = t; q < queries.rows; q += threads) {
                const auto res = hqe::search_codes(codes, queries.row(q), k);
                for (size_t j = 0; j < res.size(); ++j) out.row(q)[j] = int32_t(res[j].id);
            }
        });
    }
    for (auto& th : pool) th.join();
    return out;
}

void print_recall(const hqe::Matrix<int32_t>& result, const hqe::Matrix<int32_t>& gt,
                  const hqe::VectorStore& store, const hqe::Matrix<float>& queries) {
    std::printf("             by id   with ties\n");
    for (size_t k : {1, 10, 100}) {
        if (k > result.dim || k > gt.dim) break;
        std::printf("  recall@%-3zu %.4f  %.4f\n", k, hqe::recall_at_k(result, gt, k),
                    hqe::recall_at_k_ties(result, gt, store, queries, k));
    }
}

// fixed = true ignores bounds and sets [range_lo, range_hi] for every dimension.
void run_sq8(hqe::SQ8Bounds bounds, bool fixed, const Options& opt, const hqe::Matrix<float>& base,
             const hqe::Matrix<float>& queries, const hqe::Matrix<int32_t>& gt,
             const hqe::VectorStore& store) {
    const size_t dim = base.dim;
    const bool mm = bounds == hqe::SQ8Bounds::MinMax;
    if (fixed) std::printf("\n== SQ8 fixed range [%g, %g] ==\n", opt.range_lo, opt.range_hi);
    else if (mm) std::printf("\n== SQ8 min/max ==\n");
    else std::printf("\n== SQ8 quantile %.4g / %.4g ==\n", opt.q, 1 - opt.q);

    hqe::SQ8Quantizer sq(dim, bounds, opt.q);
    const size_t ntrain = opt.train == 0 ? base.rows : std::min(opt.train, base.rows);
    auto t0 = std::chrono::steady_clock::now();
    if (fixed) {
        sq.set_bounds(std::vector<float>(dim, opt.range_lo), std::vector<float>(dim, opt.range_hi));
    } else {
        sq.train(base.data.data(), ntrain);
        std::printf("train on %zu vectors: %.2f s\n", ntrain, seconds_since(t0));
    }

    float smin = sq.scale()[0], smax = sq.scale()[0];
    for (float s : sq.scale()) smin = std::min(smin, s), smax = std::max(smax, s);
    std::printf("step per dimension: min %.4g, max %.4g\n", smin, smax);

    hqe::CodeStore codes(sq);
    t0 = std::chrono::steady_clock::now();
    codes.add_batch(base.data.data(), base.rows);
    std::printf("encode %zu vectors: %.2f s\n", codes.size(), seconds_since(t0));
    std::printf("memory: %zu bytes/vector (float32: %zu), codes %.1f MB\n", sq.code_size(),
                dim * sizeof(float), codes.memory_bytes() / 1e6);

    // reconstruction error over the whole base
    std::vector<float> back(dim);
    double err = 0, norm = 0;
    size_t clamped = 0, exact = 0;
    for (size_t i = 0; i < base.rows; ++i) {
        const float* x = base.row(i);
        sq.decode(codes.code(uint32_t(i)), back.data());
        for (size_t j = 0; j < dim; ++j) {
            const double d = double(x[j]) - back[j];
            err += d * d;
            norm += double(x[j]) * x[j];
            exact += back[j] == x[j];
        }
        clamped += sq.count_clamped(x);
    }
    const double cells = double(base.rows) * double(dim);
    std::printf("reconstruction: MSE/vector %.4g, relative ||x-x^||^2/||x||^2 %.3e\n",
                err / base.rows, err / norm);
    std::printf("coords decoded exactly: %.2f%%, clamped: %.4f%%\n", 100.0 * exact / cells,
                100.0 * clamped / cells);

    t0 = std::chrono::steady_clock::now();
    const hqe::Matrix<int32_t> result = search_all(codes, queries, opt.k, opt.threads);
    const double sec = seconds_since(t0);
    std::printf("search_codes k=%zu: %.2f s, %.1f queries/s\n", opt.k, sec, queries.rows / sec);
    print_recall(result, gt, store, queries);
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    try {
        auto t0 = std::chrono::steady_clock::now();
        hqe::Matrix<float> base = hqe::read_fvecs(opt.base, opt.nbase);
        hqe::Matrix<float> queries = hqe::read_fvecs(opt.query, opt.nq);
        if (base.dim != queries.dim) throw std::runtime_error("base and query dims differ");
        std::printf("loaded %zu base, %zu queries, dim %zu in %.2f s\n", base.rows, queries.rows,
                    base.dim, seconds_since(t0));

        hqe::VectorStore store = hqe::VectorStore::from_matrix(base);
        hqe::BruteForceIndex bf(store);
        std::printf("\n== float32 brute force ==\n");
        t0 = std::chrono::steady_clock::now();
        const hqe::Matrix<int32_t> exact = bf.search_batch(queries, opt.k, opt.threads);
        const double sec = seconds_since(t0);
        std::printf("search k=%zu: %.2f s, %.1f queries/s\n", opt.k, sec, queries.rows / sec);
        std::printf("memory: %zu bytes/vector\n", base.dim * sizeof(float));

        if (!opt.save_gt.empty()) {
            hqe::write_ivecs(opt.save_gt, exact);
            std::printf("saved exact answers to %s\n", opt.save_gt.c_str());
        }

        hqe::Matrix<int32_t> gt;
        if (!opt.gt.empty()) {
            gt = hqe::read_ivecs(opt.gt, queries.rows);
            if (gt.rows != queries.rows) throw std::runtime_error("ground truth has fewer rows than queries");
            std::printf("float32 vs %s:\n", opt.gt.c_str());
            print_recall(exact, gt, store, queries);
        } else {
            gt = exact;
            std::printf("ground truth: computed here (exact float32 top-%zu)\n", opt.k);
        }

        const bool both = opt.bounds == "both";
        if (both || opt.bounds == "minmax")
            run_sq8(hqe::SQ8Bounds::MinMax, false, opt, base, queries, gt, store);
        if (both || opt.bounds == "quantile")
            run_sq8(hqe::SQ8Bounds::Quantile, false, opt, base, queries, gt, store);
        if (opt.bounds == "fixed") run_sq8(hqe::SQ8Bounds::MinMax, true, opt, base, queries, gt, store);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
