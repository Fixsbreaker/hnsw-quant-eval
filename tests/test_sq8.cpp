// SQ8Quantizer: bounds, encoding, decoding, distance on codes.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "hqe/sq8_quantizer.h"
#include "hqe/distance.h"

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)

int main() {
    // 1. min/max bounds on a tiny hand-made set
    {
        const float data[] = {0, 10, -1, 5, 20, 1, 10, 30, 1};  // 3 vectors, dim 3
        hqe::SQ8Quantizer q(3);
        CHECK(!q.is_trained());
        q.train(data, 3);
        CHECK(q.is_trained());
        CHECK(q.code_size() == 3);
        CHECK(q.lo()[0] == 0 && q.hi()[0] == 10);
        CHECK(q.lo()[1] == 10 && q.hi()[1] == 30);
        CHECK(q.lo()[2] == -1 && q.hi()[2] == 1);

        uint8_t c[3];
        q.encode(data, c);  // the minimum of every dimension -> 0
        CHECK(c[0] == 0 && c[1] == 0 && c[2] == 0);
        q.encode(data + 6, c);  // 10, 30, 1: the maximum -> 255
        CHECK(c[0] == 255 && c[1] == 255 && c[2] == 255);

        // values outside the range are clamped
        const float out[] = {-100, 1000, 0};
        q.encode(out, c);
        CHECK(c[0] == 0 && c[1] == 255 && (c[2] == 127 || c[2] == 128));
        CHECK(q.count_clamped(out) == 2);
    }

    // 2. integers 0..255 with range exactly [0, 255]: lossless
    {
        const size_t dim = 4;
        std::vector<float> data;
        for (int v = 0; v < 256; ++v)
            for (size_t j = 0; j < dim; ++j) data.push_back(float(v));
        hqe::SQ8Quantizer q(dim);
        q.train(data.data(), 256);
        std::vector<uint8_t> c(dim);
        std::vector<float> back(dim);
        for (int v = 0; v < 256; ++v) {
            q.encode(&data[v * dim], c.data());
            q.decode(c.data(), back.data());
            for (size_t j = 0; j < dim; ++j) CHECK(c[j] == v && back[j] == float(v));
        }
    }

    // 3. constant dimension does not break anything
    {
        const float data[] = {3, 1, 3, 2, 3, 5};
        hqe::SQ8Quantizer q(2);
        q.train(data, 3);
        uint8_t c[2];
        float back[2];
        q.encode(data, c);
        q.decode(c, back);
        CHECK(c[0] == 0 && back[0] == 3.0f);
    }

    // 4. random data: decode error <= half a step, distance on codes == distance
    //    to the decoded vector, quantile bounds are inside min/max and clamp ~2q
    {
        const size_t dim = 64, n = 20000;
        std::mt19937 rng(11);
        std::normal_distribution<float> gauss(0, 1);
        std::vector<float> data(n * dim);
        for (auto& x : data) x = gauss(rng);

        hqe::SQ8Quantizer mm(dim, hqe::SQ8Bounds::MinMax);
        hqe::SQ8Quantizer qt(dim, hqe::SQ8Bounds::Quantile, 0.01);
        mm.train(data.data(), n);
        qt.train(data.data(), n);

        size_t clamped = 0;
        std::vector<uint8_t> c(dim);
        std::vector<float> back(dim);
        for (size_t i = 0; i < n; ++i) {
            const float* x = &data[i * dim];
            mm.encode(x, c.data());
            mm.decode(c.data(), back.data());
            for (size_t j = 0; j < dim; ++j)
                CHECK(std::fabs(back[j] - x[j]) <= 0.5f * mm.scale()[j] * 1.001f);
            CHECK(mm.count_clamped(x) == 0);
            clamped += qt.count_clamped(x);
        }
        for (size_t j = 0; j < dim; ++j) {
            CHECK(qt.lo()[j] >= mm.lo()[j] && qt.hi()[j] <= mm.hi()[j]);
            CHECK(qt.scale()[j] < mm.scale()[j]);
        }
        const double share = double(clamped) / double(n * dim);
        CHECK(share > 0.015 && share < 0.025);  // about 2 * 1%

        const float* query = &data[5 * dim];
        auto dc = qt.distance_computer(query);
        for (size_t i = 0; i < 100; ++i) {
            qt.encode(&data[i * dim], c.data());
            qt.decode(c.data(), back.data());
            const float a = (*dc)(c.data());
            const float b = hqe::l2_sqr(query, back.data(), dim);
            CHECK(std::fabs(a - b) <= 1e-4f * (1.0f + b));
        }

        // search over codes finds the vector itself first
        hqe::CodeStore store(mm);
        store.add_batch(data.data(), 2000);
        CHECK(store.memory_bytes() == 2000 * dim);
        const auto res = hqe::search_codes(store, &data[123 * dim], 5);
        CHECK(res.size() == 5 && res[0].id == 123);
    }

    // 5. bad input
    {
        bool thrown = false;
        try { hqe::SQ8Quantizer bad(8, hqe::SQ8Bounds::Quantile, 0.7); } catch (...) { thrown = true; }
        CHECK(thrown);
        thrown = false;
        hqe::SQ8Quantizer q(2);
        uint8_t c[2];
        const float x[2] = {0, 0};
        try { q.encode(x, c); } catch (...) { thrown = true; }
        CHECK(thrown);
    }

    std::puts("test_sq8: ok");
    return 0;
}
