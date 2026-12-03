#include <algorithm>
#include <atomic>
#include <numeric>

#include "check.h"
#include "bench_metrics.h"

int main() {
    using namespace hqe::bench;
    hqe::Matrix<float> q;
    q.rows = 33;
    q.dim = 1;
    q.data.resize(q.rows);
    std::iota(q.data.begin(), q.data.end(), 0.f);
    Config cfg;
    cfg.k = 1;
    cfg.warmup_passes = 1;
    cfg.repeats = 3;
    const auto order = query_order(q.rows, cfg);
    CHECK(order == query_order(q.rows, cfg));
    auto sorted = order;
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 0; i < q.rows; ++i) CHECK(sorted[i] == i);
    ++cfg.seed;
    CHECK(order != query_order(q.rows, cfg));
    std::atomic<size_t> calls{0};
    SearchFn search = [&](const float* x, size_t k, int32_t* out) {
        CHECK(k == 1);
        ++calls;
        out[0] = int32_t(x[0]);
    };
    hqe::Matrix<int32_t> ids;
    auto st = measure_single_thread(search, q, cfg, &ids);
    CHECK(calls == q.rows * 4);
    CHECK(ids.rows == q.rows && ids.dim == 1);
    for (size_t i = 0; i < q.rows; ++i) CHECK(ids.row(i)[0] == int32_t(i));
    CHECK(st.qps_best > 0 && st.p50_us <= st.p95_us && st.p95_us <= st.p99_us);
    calls = 0;
    auto mt = measure_multi_thread(search, q, cfg, 2);
    CHECK(mt.threads == 2 && mt.qps_best > 0 && calls == q.rows * 4);
    CHECK(percentile({4, 1, 3, 2}, 50) == 2);
    CHECK(percentile({4, 1, 3, 2}, 99) == 4);
    CHECK_THROWS(percentile({1}, -1));
    cfg.repeats = 0;
    CHECK_THROWS(measure_single_thread(search, q, cfg));
    CHECK_THROWS(measure_multi_thread(search, q, cfg));
    cfg.repeats = 1;
    CHECK_THROWS(measure_single_thread(search, {}, cfg));
    std::puts("benchmark warmup/repeats, original answer order and percentiles: ok");
}
