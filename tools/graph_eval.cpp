// Builds the graph index on SIFT1M (or a prefix of the base) and measures
// accuracy against exact answers for several values of ef.
//
// Usage: graph_eval [--data DIR] [--base N] [--queries N] [--M M] [--efc EF]
//                   [--heuristic 0|1] [--seed S] [--ef 10,20,40] [--gt FILE] [--csv FILE]
//   --base 0   use the full base (official ground truth)
//   --gt FILE  exact answers for this base; by default data/sift/gt_base<N>_k100.ivecs,
//              computed with brute force if the file is missing

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "hqe/brute_force.h"
#include "hqe/dataset.h"
#include "hqe/hnsw.h"
#include "hqe/metrics.h"
#include "hqe/vector_store.h"

namespace {

struct Options {
    std::string data = "data/sift";
    size_t base = 10000;
    size_t queries = 1000;
    hqe::HnswParams params;
    std::vector<size_t> ef = {10, 20, 40, 80, 160, 320};
    std::string gt;
    std::string csv;
};

[[noreturn]] void usage() {
    std::fprintf(stderr,
                 "usage: graph_eval [--data DIR] [--base N] [--queries N] [--M M] [--efc EF]\n"
                 "                  [--heuristic 0|1] [--seed S] [--ef 10,20,40] [--gt FILE]\n"
                 "                  [--csv FILE]\n");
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
        if (!std::strcmp(a, "--data")) o.data = v;
        else if (!std::strcmp(a, "--base")) o.base = std::strtoull(v, nullptr, 10);
        else if (!std::strcmp(a, "--queries")) o.queries = std::strtoull(v, nullptr, 10);
        else if (!std::strcmp(a, "--M")) o.params.M = std::strtoull(v, nullptr, 10);
        else if (!std::strcmp(a, "--efc")) o.params.ef_construction = std::strtoull(v, nullptr, 10);
        else if (!std::strcmp(a, "--heuristic")) o.params.heuristic = std::strtoul(v, nullptr, 10) != 0;
        else if (!std::strcmp(a, "--seed")) o.params.seed = std::strtoull(v, nullptr, 10);
        else if (!std::strcmp(a, "--ef")) o.ef = parse_list(v);
        else if (!std::strcmp(a, "--gt")) o.gt = v;
        else if (!std::strcmp(a, "--csv")) o.csv = v;
        else usage();
    }
    if (o.ef.empty()) usage();
    return o;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    const size_t k = 10;
    try {
        hqe::Dataset ds = hqe::load_sift1m(opt.data, opt.base, opt.queries);
        hqe::VectorStore store = hqe::VectorStore::from_matrix(ds.base);
        ds.base = {};
        std::printf("base %zu, queries %zu, M %zu, efConstruction %zu, %s neighbour selection\n",
                    store.size(), ds.query.rows, opt.params.M, opt.params.ef_construction,
                    opt.params.heuristic ? "heuristic" : "simple");

        // Exact answers.
        hqe::Matrix<int32_t> gt;
        std::string gt_path = opt.gt;
        if (gt_path.empty() && opt.base != 0)
            gt_path = opt.data + "/gt_base" + std::to_string(store.size()) + "_k100.ivecs";
        if (opt.base == 0 && opt.gt.empty()) {
            gt = std::move(ds.groundtruth);
        } else if (std::filesystem::exists(gt_path)) {
            gt = hqe::read_ivecs(gt_path, ds.query.rows);
        } else {
            std::printf("no %s, computing exact answers with brute force\n", gt_path.c_str());
            gt = hqe::BruteForceIndex(store).search_batch(ds.query, k);
        }
        if (gt.rows != ds.query.rows || gt.dim < k)
            throw std::runtime_error("ground truth does not match the queries");

        hqe::HnswIndex graph(store, opt.params);
        auto t0 = std::chrono::steady_clock::now();
        graph.build();
        const double build_sec = seconds_since(t0);
        std::printf("build: %.2f s, links %.1f MB, %.0f distances per insert\n", build_sec,
                    graph.memory_bytes() / 1e6, double(graph.distance_count()) / store.size());

        const hqe::GraphStats st = graph.stats();
        std::printf("graph: %zu nodes, degree min/avg/max %zu/%.1f/%zu, reachable %zu (%.2f%%), "
                    "without incoming links %zu\n",
                    st.nodes, st.min_degree, st.avg_degree, st.max_degree, st.reachable,
                    100.0 * st.reachable / st.nodes, st.no_in_links);
        std::printf("layers:");
        for (size_t l = 0; l < st.nodes_per_level.size(); ++l)
            std::printf(" L%zu=%zu", l, st.nodes_per_level[l]);
        std::printf("\n");

        std::FILE* csv = opt.csv.empty() ? nullptr : std::fopen(opt.csv.c_str(), "w");
        if (csv)
            std::fprintf(csv, "base,M,efc,heuristic,ef,recall1,recall10,qps,distances,build_s,"
                              "reachable,links_mb\n");

        std::printf("%6s %9s %9s %10s %12s %10s\n", "ef", "recall@1", "recall@10", "queries/s",
                    "dist/query", "vs brute");
        hqe::Matrix<int32_t> result;
        result.rows = ds.query.rows;
        result.dim = k;
        for (size_t ef : opt.ef) {
            result.data.assign(result.rows * k, -1);
            graph.reset_distance_count();
            t0 = std::chrono::steady_clock::now();
            for (size_t q = 0; q < ds.query.rows; ++q) {
                const auto nn = graph.search(ds.query.row(q), k, ef);
                for (size_t j = 0; j < nn.size(); ++j) result.row(q)[j] = int32_t(nn[j].id);
            }
            const double sec = seconds_since(t0);
            const double r1 = hqe::recall_at_k_ties(result, gt, store, ds.query, 1);
            const double r10 = hqe::recall_at_k_ties(result, gt, store, ds.query, k);
            const double per_query = double(graph.distance_count()) / ds.query.rows;
            std::printf("%6zu %9.4f %9.4f %10.0f %12.0f %9.1fx\n", ef, r1, r10,
                        ds.query.rows / sec, per_query, store.size() / per_query);
            if (csv)
                std::fprintf(csv, "%zu,%zu,%zu,%d,%zu,%.4f,%.4f,%.1f,%.1f,%.3f,%zu,%.2f\n",
                             store.size(), opt.params.M, opt.params.ef_construction,
                             int(opt.params.heuristic), ef, r1, r10, ds.query.rows / sec,
                             per_query, build_sec, st.reachable, graph.memory_bytes() / 1e6);
        }
        if (csv) std::fclose(csv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
