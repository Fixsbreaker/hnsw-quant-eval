#include <memory>
#include <random>
#include <vector>

#include "check.h"
#include "hqe/distance.h"

static void check(const int8_t* a, const int8_t* b, size_t dim) {
    int64_t l2 = 0, ip = 0;
    for (size_t i = 0; i < dim; ++i) {
        const int64_t x = a[i], y = b[i];
        l2 += (x - y) * (x - y);
        ip += x * y;
    }
    CHECK(hqe::l2_sqr_int8(a, b, dim) == l2);
    CHECK(hqe::inner_product_int8(a, b, dim) == ip);
}

int main() {
    std::mt19937 rng(44);
    for (size_t dim = 0; dim <= 1030; ++dim) {
        for (size_t trial = 0; trial < 4; ++trial) {
            const size_t oa = (dim + trial) % 17, ob = (3 * dim + trial) % 19;
            auto aa = std::make_unique<int8_t[]>(dim + oa);
            auto bb = std::make_unique<int8_t[]>(dim + ob);
            int8_t* a = aa.get() + oa;
            int8_t* b = bb.get() + ob;
            for (size_t i = 0; i < dim; ++i) {
                a[i] = trial < 2 ? int8_t(int(rng() % 256) - 128) : int8_t(-128);
                b[i] = trial < 2 ? int8_t(int(rng() % 256) - 128) : int8_t(trial == 2 ? 127 : -128);
            }
            check(a, b, dim);
        }
    }
    // All byte pairs across SIMD lanes, rather than just scalar tails.
    for (int x = -128; x <= 127; ++x) {
        std::vector<int8_t> a(256, int8_t(x)), b(256);
        for (int y = -128; y <= 127; ++y) b[size_t(y + 128)] = int8_t(y);
        check(a.data(), b.data(), a.size());
    }
    // Cross multiple reduction blocks and exceed INT32_MAX in the final sum.
    for (size_t dim : {4095, 4096, 4097, 1'000'003}) {
        std::vector<int8_t> a(dim, -128), b(dim, 127);
        check(a.data(), b.data(), dim);
        check(a.data(), a.data(), dim);
    }
    check(nullptr, nullptr, 0);
    std::printf("signed int8 kernels: %s, exact reference checks passed\n", hqe::int8_kernel_name());
}
