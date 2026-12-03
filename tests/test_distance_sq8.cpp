#include <algorithm>
#include <cmath>
#include <memory>
#include <random>

#include "check.h"
#include "hqe/distance.h"

int main() {
    std::mt19937 rng(45);
    std::uniform_real_distribution<float> uni(-5, 5);
    for (size_t dim = 0; dim <= 1030; ++dim) {
        for (size_t trial = 0; trial < 4; ++trial) {
            const size_t off = (dim + trial) % 7;
            auto qq = std::make_unique<float[]>(dim + off);
            auto ss = std::make_unique<float[]>(dim + off);
            auto cc = std::make_unique<uint8_t[]>(dim + off);
            float* q = qq.get() + off;
            float* s = ss.get() + off;
            uint8_t* c = cc.get() + off;
            double ref = 0, magnitude = 0;
            for (size_t i = 0; i < dim; ++i) {
                // Vary scale per coordinate, including constant dimensions.
                s[i] = i % 7 == 0 ? 0 : std::ldexp(float(1 + rng() % 10), -12 + int(i % 8));
                c[i] = trial < 2 ? uint8_t(rng() % 256) : uint8_t(trial == 2 ? 255 : 0);
                q[i] = trial == 1 ? float(c[i]) * s[i] : uni(rng);
                const double decoded = double(c[i]) * s[i];
                const double d = double(q[i]) - decoded;
                ref += d * d;
                magnitude += double(q[i]) * q[i] + decoded * decoded;
            }
            const double bound = (dim + 8) * std::ldexp(1., -24) * magnitude;
            CHECK(std::abs(hqe::sq8_l2(q, s, c, dim) - ref) <= bound);
            CHECK(std::abs(hqe::sq8_l2_scalar(q, s, c, dim) - ref) <= bound);
        }
    }
    CHECK(hqe::sq8_l2(nullptr, nullptr, nullptr, 0) == 0);
    std::puts("SQ8 per-coordinate scales, byte endpoints, tails and zero scales: ok");
}
