#include <algorithm>
#include <cmath>
#include <memory>
#include <random>

#include "check.h"
#include "hqe/distance.h"

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uni(-1, 1);
    size_t checks = 0;
    for (size_t dim = 0; dim <= 1030; ++dim) {
        for (size_t trial = 0; trial < 4; ++trial) {
            const size_t oa = (dim + trial) % 7, ob = (3 * dim + trial) % 5;
            // No padding after either vector: ASan catches any SIMD overread.
            auto aa = std::make_unique<float[]>(dim + oa);
            auto bb = std::make_unique<float[]>(dim + ob);
            float* a = aa.get() + oa;
            float* b = bb.get() + ob;
            double l2 = 0, ip = 0, mag = 0;
            for (size_t i = 0; i < dim; ++i) {
                a[i] = trial < 2 ? uni(rng) : float(rng() % 256);
                b[i] = trial < 2 ? uni(rng) : float(rng() % 256);
                const double d = double(a[i]) - b[i];
                l2 += d * d;
                ip += double(a[i]) * b[i];
                mag += std::abs(double(a[i]) * b[i]);
            }
            const double u = std::ldexp(1.0, -24);
            CHECK(std::abs(hqe::l2_sqr(a, b, dim) - l2) <= (dim + 3) * u * l2);
            CHECK(std::abs(hqe::inner_product(a, b, dim) - ip) <= (dim + 2) * u * mag);
            checks += 2;
        }
    }
    CHECK(hqe::l2_sqr(nullptr, nullptr, 0) == 0);
    CHECK(hqe::inner_product(nullptr, nullptr, 0) == 0);
    std::printf("float kernels: %s, %zu reference checks\n", hqe::distance_kernel_name(), checks);
}
