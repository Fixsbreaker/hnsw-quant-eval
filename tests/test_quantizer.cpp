// FlatQuantizer + search_codes must return exactly what BruteForceIndex returns.
// This proves the interface is enough for the index, before SQ8 / PQ exist.

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "hqe/flat_quantizer.h"
#include "hqe/brute_force.h"
#include "hqe/vector_store.h"

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)

int main() {
    const size_t dim = 128, n = 5000, nq = 50, k = 10;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uni(0, 255);
    std::vector<float> base(n * dim), queries(nq * dim);
    for (auto& x : base) x = uni(rng);
    for (auto& x : queries) x = uni(rng);

    hqe::FlatQuantizer fq(dim);
    hqe::CodeStore codes(fq);
    codes.add_batch(base.data(), n);
    CHECK(codes.size() == n);
    CHECK(codes.memory_bytes() == n * dim * 4);

    std::vector<float> back(dim);
    fq.decode(codes.code(17), back.data());
    for (size_t j = 0; j < dim; ++j) CHECK(back[j] == base[17 * dim + j]);

    hqe::VectorStore store(dim);
    store.add_batch(base.data(), n);
    hqe::BruteForceIndex bf(store);

    for (size_t q = 0; q < nq; ++q) {
        const auto a = hqe::search_codes(codes, &queries[q * dim], k);
        const auto b = bf.search(&queries[q * dim], k);
        CHECK(a.size() == b.size());
        for (size_t j = 0; j < k; ++j) CHECK(a[j].id == b[j].id && a[j].dist == b[j].dist);
    }
    std::puts("test_quantizer: ok");
    return 0;
}
