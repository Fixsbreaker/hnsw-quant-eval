// Kernel throughput only: separate from search recall, heap and graph overhead.
// One untimed pass, then seven repeats; report median and best ns/distance.
// The scalar rows use ordinary -O3 loops (compiler auto-vectorization allowed).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench_build_info.h"
#include "bench_harness.h"
#include "hqe/distance.h"

namespace {
volatile double sink = 0;

template <typename F>
void measure(const char* set, size_t dim, const char* metric, const char* impl,
             size_t n, size_t passes, F&& f) {
    double checksum = 0;
    for (size_t i = 0; i < n; ++i) checksum += double(f(i));
    sink = checksum;
    std::vector<double> ns;
    for (int repeat = 0; repeat < 7; ++repeat) {
        checksum = 0;
        const auto start = std::chrono::steady_clock::now();
        for (size_t p = 0; p < passes; ++p)
            for (size_t i = 0; i < n; ++i) checksum += double(f(i));
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        sink = checksum;
        ns.push_back(seconds * 1e9 / double(n * passes));
    }
    std::sort(ns.begin(), ns.end());
    std::printf("%s,%zu,%s,%s,%.3f,%.3f\n", set, dim, metric, impl, ns[3], ns[0]);
    std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2) {
        std::fprintf(stderr, "usage: distance_bench [repository-directory]\n");
        return 2;
    }
    hqe::bench::prefer_performance_cores();
    auto info = hqe::bench::collect_run_info(argc == 2 ? argv[1] : ".", HQE_BENCH_FLAGS, 12345, HQE_BUILD_COMMIT);
    hqe::bench::print_run_info(stdout, info, "# ");
    std::printf("# float_kernel: %s; signed_int8_kernel: %s; sq8_kernel: %s\n",
                hqe::distance_kernel_name(), hqe::int8_kernel_name(), hqe::sq8_kernel_name());
    std::puts("# Synthetic inputs; working-set budget is per representation, not identical vector count.");
    std::puts("# Seven repeats, one warmup; plain compiler loops vs selected kernels; no fast-math.");
    std::puts("set,dim,metric,implementation,median_ns,best_ns");
    for (size_t bytes : {size_t(64 * 1024), size_t(16 * 1024 * 1024)}) {
        const char* set = bytes < 100000 ? "64KiB" : "16MiB";
        for (size_t dim : {size_t(128), size_t(768)}) {
            std::mt19937 rng(12345);
            const size_t nf = bytes / sizeof(float) / dim, nb = bytes / dim;
            const size_t pf = std::max<size_t>(1, 200000 / nf);
            const size_t pb = std::max<size_t>(1, 200000 / nb);
            std::vector<float> base(nf * dim), q(dim), scale(dim);
            std::vector<int8_t> codes(nb * dim), iq(dim);
            std::vector<uint8_t> ucodes(nb * dim);
            for (float& x : base) x = float(int(rng() % 2001) - 1000) / 1000;
            for (size_t j = 0; j < dim; ++j) {
                q[j] = float(int(rng() % 2001) - 1000) / 1000;
                iq[j] = int8_t(int(rng() % 256) - 128);
                scale[j] = float(1 + j % 11) / 1024;
            }
            for (size_t j = 0; j < codes.size(); ++j) {
                ucodes[j] = uint8_t(rng() % 256);
                codes[j] = int8_t(int(ucodes[j]) - 128);
            }
            // Check the production SQ8 formula before timing any sample.
            for (size_t j = 0; j < nb; ++j) {
                const uint8_t* c = ucodes.data() + j * dim;
                const float a = hqe::sq8_l2_scalar(q.data(), scale.data(), c, dim);
                const float b = hqe::sq8_l2(q.data(), scale.data(), c, dim);
                if (std::abs(a - b) > 1e-4f * (1 + a))
                    throw std::runtime_error("SQ8 accuracy check failed");
            }
#define FLOAT_ROW(metric, impl, fn) \
            measure(set, dim, metric, impl, nf, pf, [&](size_t j) { \
                return fn(q.data(), base.data() + j * dim, dim); });
            FLOAT_ROW("float_l2", "plain", hqe::l2_sqr_scalar)
            FLOAT_ROW("float_l2", "selected", hqe::l2_sqr)
            FLOAT_ROW("float_ip", "plain", hqe::inner_product_scalar)
            FLOAT_ROW("float_ip", "selected", hqe::inner_product)
#undef FLOAT_ROW
#define BYTE_ROW(metric, impl, fn) \
            measure(set, dim, metric, impl, nb, pb, [&](size_t j) { \
                return fn(iq.data(), codes.data() + j * dim, dim); });
            BYTE_ROW("signed_int8_l2", "plain", hqe::l2_sqr_int8_scalar)
            BYTE_ROW("signed_int8_l2", "selected", hqe::l2_sqr_int8)
            BYTE_ROW("signed_int8_ip", "plain", hqe::inner_product_int8_scalar)
            BYTE_ROW("signed_int8_ip", "selected", hqe::inner_product_int8)
#undef BYTE_ROW
            measure(set, dim, "sq8_adc", "plain", nb, pb, [&](size_t j) {
                return hqe::sq8_l2_scalar(q.data(), scale.data(), ucodes.data() + j * dim, dim); });
            measure(set, dim, "sq8_adc", "selected", nb, pb, [&](size_t j) {
                return hqe::sq8_l2(q.data(), scale.data(), ucodes.data() + j * dim, dim); });
        }
    }
}
