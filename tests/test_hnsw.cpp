#include <random>
#include <vector>

#include "check.h"
#include "hqe/brute_force.h"
#include "hqe/hnsw.h"
#include "hqe/metrics.h"

using namespace hqe;

static Matrix<float> random_matrix(size_t rows, size_t dim, std::mt19937& rng) {
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    Matrix<float> m;
    m.rows = rows;
    m.dim = dim;
    for (size_t i = 0; i < rows * dim; ++i) m.data.push_back(uni(rng));
    return m;
}

static Matrix<int32_t> to_ids(const std::vector<std::vector<Neighbor>>& res, size_t k) {
    Matrix<int32_t> m;
    m.rows = res.size();
    m.dim = k;
    m.data.assign(m.rows * k, -1);
    for (size_t q = 0; q < res.size(); ++q)
        for (size_t j = 0; j < res[q].size() && j < k; ++j) m.row(q)[j] = int32_t(res[q][j].id);
    return m;
}

int main() {
    std::mt19937 rng(1);
    const Matrix<float> base = random_matrix(3000, 24, rng);
    const Matrix<float> queries = random_matrix(100, 24, rng);
    VectorStore store = VectorStore::from_matrix(base);
    const size_t k = 10;

    BruteForceIndex bf(store);
    const Matrix<int32_t> gt = bf.search_batch(queries, k, 1);

    // Empty index answers nothing.
    HnswIndex graph(store, {16, 100});
    CHECK(graph.search(queries.row(0), k, 50).empty());

    graph.build();
    CHECK(graph.size() == store.size());
    CHECK_THROWS(graph.add(0));
    CHECK_THROWS(graph.add(uint32_t(store.size())));

    std::vector<std::vector<Neighbor>> res;
    for (size_t q = 0; q < queries.rows; ++q) {
        res.push_back(graph.search(queries.row(q), k, 100));
        CHECK(res.back().size() == k);
        for (size_t j = 1; j < k; ++j) CHECK(res.back()[j - 1].dist <= res.back()[j].dist);
    }
    const double recall = recall_at_k(to_ids(res, k), gt, k);
    std::printf("graph recall@10 = %.3f\n", recall);
    CHECK(recall >= 0.95);

    // Every node must be reachable and respect the link limit.
    const GraphStats st = graph.stats();
    CHECK(st.nodes == store.size());
    CHECK(st.reachable == store.size());
    CHECK(st.max_degree <= 2 * 16);
    CHECK(st.min_degree >= 1);

    // Layers: each one is smaller than the one below, about M times.
    CHECK(st.max_level >= 1 && graph.max_level() == st.max_level);
    CHECK(st.nodes_per_level[0] == store.size());
    for (size_t l = 1; l < st.nodes_per_level.size(); ++l)
        CHECK(st.nodes_per_level[l] < st.nodes_per_level[l - 1]);
    CHECK(st.nodes_per_level[1] > store.size() / 40 && st.nodes_per_level[1] < store.size() / 8);

    // More candidates never hurts much and ef >= k is enforced.
    CHECK(graph.search(queries.row(0), k, 1).size() == k);

    // Same insert order gives the same graph.
    HnswIndex again(store, {16, 100});
    again.build();
    for (size_t q = 0; q < 10; ++q) {
        const auto a = graph.search(queries.row(q), k, 40);
        const auto b = again.search(queries.row(q), k, 40);
        for (size_t j = 0; j < k; ++j) CHECK(a[j].id == b[j].id);
    }

    // Simple selection still works on uniform data, the heuristic is the default.
    CHECK(graph.params().heuristic);
    HnswParams simple_params{16, 100};
    simple_params.heuristic = false;
    HnswIndex simple(store, simple_params);
    simple.build();
    std::vector<std::vector<Neighbor>> res_simple;
    for (size_t q = 0; q < queries.rows; ++q) res_simple.push_back(simple.search(queries.row(q), k, 100));
    CHECK(recall_at_k(to_ids(res_simple, k), gt, k) >= 0.95);

    // Clustered data: tight far-apart clusters are where keeping only the
    // closest neighbours breaks the graph. The heuristic must keep it connected.
    std::normal_distribution<float> noise(0.0f, 0.01f);
    Matrix<float> clustered;
    clustered.rows = 2000;
    clustered.dim = 8;
    for (size_t i = 0; i < clustered.rows; ++i)
        for (size_t j = 0; j < clustered.dim; ++j)
            clustered.data.push_back(float((i % 20) * 10 + (j == 0 ? i % 20 : 0)) + noise(rng));
    VectorStore cstore = VectorStore::from_matrix(clustered);
    HnswIndex cgraph(cstore, {8, 50});
    cgraph.build();
    CHECK(cgraph.stats().reachable == cstore.size());

    // A base vector finds itself.
    CHECK(graph.search(base.row(42), 1, 50)[0].id == 42);

    std::puts("test_hnsw: ok");
    return 0;
}
