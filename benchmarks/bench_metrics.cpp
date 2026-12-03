#include "bench_metrics.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <stdexcept>

#include <sys/resource.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace hqe {
namespace bench {

namespace {

Matrix<int32_t> make_out(size_t rows, size_t k) {
    Matrix<int32_t> m;
    m.rows = rows;
    m.dim = k;
    m.data.assign(rows * k, -1);
    return m;
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

}  // namespace

double percentile(std::vector<double> v, double p) {
    if (!std::isfinite(p) || p < 0 || p > 100) throw std::invalid_argument("invalid percentile");
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    // nearest rank: smallest value with at least p% of the sample at or below it
    size_t rank = size_t(std::ceil(p / 100.0 * double(v.size())));
    rank = std::min(std::max<size_t>(rank, 1), v.size());
    return v[rank - 1];
}

SingleThreadStats measure_single_thread(const SearchFn& search, const Matrix<float>& queries,
                                        const Config& cfg, Matrix<int32_t>* ids) {
    validate(queries, cfg);
    using clock = std::chrono::steady_clock;
    const std::vector<uint32_t> order = query_order(queries.rows, cfg);
    Matrix<int32_t> out = make_out(queries.rows, cfg.k);

    for (int w = 0; w < cfg.warmup_passes; ++w)
        for (uint32_t q : order) search(queries.row(q), cfg.k, out.row(q));

    std::vector<double> lat_us;
    lat_us.reserve(size_t(cfg.repeats) * queries.rows);
    std::vector<double> pass_s;
    for (int r = 0; r < cfg.repeats; ++r) {
        const auto p0 = clock::now();
        for (uint32_t q : order) {
            const auto t0 = clock::now();
            search(queries.row(q), cfg.k, out.row(q));
            lat_us.push_back(std::chrono::duration<double, std::micro>(clock::now() - t0).count());
        }
        pass_s.push_back(std::chrono::duration<double>(clock::now() - p0).count());
    }

    SingleThreadStats s;
    const double n = double(queries.rows);
    s.qps_best = n / *std::min_element(pass_s.begin(), pass_s.end());
    s.qps_median = n / median_of(pass_s);
    s.p50_us = percentile(lat_us, 50);
    s.p95_us = percentile(lat_us, 95);
    s.p99_us = percentile(lat_us, 99);
    s.mean_us = std::accumulate(lat_us.begin(), lat_us.end(), 0.0) / double(lat_us.size());
    s.max_us = *std::max_element(lat_us.begin(), lat_us.end());
    if (ids) *ids = std::move(out);
    return s;
}

MultiThreadStats measure_multi_thread(const SearchFn& search, const Matrix<float>& queries,
                                      const Config& cfg, unsigned threads) {
    validate(queries, cfg);
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    threads = unsigned(std::min<size_t>(threads, queries.rows));
    const std::vector<uint32_t> order = query_order(queries.rows, cfg);
    Matrix<int32_t> out = make_out(queries.rows, cfg.k);

    auto pass = [&] {
        std::atomic<size_t> next{0};
        auto worker = [&] {
            if (cfg.high_qos) prefer_performance_cores();
            // small chunks keep the shared counter cheap and the load balanced
            const size_t chunk = 16;
            for (;;) {
                const size_t begin = next.fetch_add(chunk, std::memory_order_relaxed);
                if (begin >= order.size()) break;
                const size_t end = std::min(order.size(), begin + chunk);
                for (size_t i = begin; i < end; ++i)
                    search(queries.row(order[i]), cfg.k, out.row(order[i]));
            }
        };
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    };

    for (int w = 0; w < cfg.warmup_passes; ++w) pass();
    std::vector<double> pass_s;
    for (int r = 0; r < cfg.repeats; ++r) pass_s.push_back(time_once(pass));

    MultiThreadStats s;
    s.threads = threads;
    const double n = double(queries.rows);
    s.qps_best = n / *std::min_element(pass_s.begin(), pass_s.end());
    s.qps_median = n / median_of(pass_s);
    return s;
}

MemInfo memory_now() {
    MemInfo m;
#if defined(__APPLE__)
    mach_task_basic_info_data_t basic{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&basic),
                  &count) == KERN_SUCCESS)
        m.rss_bytes = basic.resident_size;
    task_vm_info_data_t vm{};
    count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &count) ==
        KERN_SUCCESS)
        m.footprint_bytes = vm.phys_footprint;
#else
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("VmRSS:", 0) == 0) m.rss_bytes = std::stoull(line.substr(6)) * 1024;  // kB
#endif
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#if defined(__APPLE__)
        m.peak_rss_bytes = uint64_t(ru.ru_maxrss);  // bytes on macOS
#else
        m.peak_rss_bytes = uint64_t(ru.ru_maxrss) * 1024;  // kilobytes on Linux
#endif
    }
    return m;
}

void write_csv_header(std::FILE* f) {
    std::fprintf(f,
                 "index,base,queries,M,efc,ef,build_s,recall10,qps_1t_best,qps_1t_median,"
                 "p50_us,p95_us,p99_us,mean_us,max_us,threads,qps_mt_best,qps_mt_median,"
                 "index_bytes,rss_bytes,peak_rss_bytes,footprint_bytes\n");
}

void write_csv_row(std::FILE* f, const ResultRow& r) {
    std::fprintf(f, "%s,%zu,%zu,%zu,%zu,%zu,%.3f,%.4f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%u,%.1f,%.1f,%llu,%llu,%llu,%llu\n",
                 r.index.c_str(), r.base, r.queries, r.M, r.ef_construction, r.ef, r.build_s,
                 r.recall10, r.st.qps_best, r.st.qps_median, r.st.p50_us, r.st.p95_us, r.st.p99_us,
                 r.st.mean_us, r.st.max_us, r.mt.threads, r.mt.qps_best, r.mt.qps_median,
                 static_cast<unsigned long long>(r.index_bytes),
                 static_cast<unsigned long long>(r.mem.rss_bytes),
                 static_cast<unsigned long long>(r.mem.peak_rss_bytes),
                 static_cast<unsigned long long>(r.mem.footprint_bytes));
}

void print_table(std::FILE* f, const std::vector<ResultRow>& rows) {
    std::fprintf(f, "%-10s %7s %6s %4s %9s %8s %9s %8s %8s %8s %10s %8s %8s %8s\n", "index", "base",
                 "nq", "ef", "build s", "rec@10", "QPS 1t", "p50 us", "p95 us", "p99 us",
                 "QPS mt", "idx MB", "RSS MB", "peak MB");
    for (const ResultRow& r : rows) {
        const std::string ef = r.ef ? std::to_string(r.ef) : "-";
        std::fprintf(f, "%-10s %7zu %6zu %4s %9.2f %8.4f %9.0f %8.1f %8.1f %8.1f %10.0f %8.1f %8.1f %8.1f\n",
                     r.index.c_str(), r.base, r.queries, ef.c_str(), r.build_s, r.recall10,
                     r.st.qps_best, r.st.p50_us, r.st.p95_us, r.st.p99_us, r.mt.qps_best,
                     r.index_bytes / 1e6, r.mem.rss_bytes / 1e6, r.mem.peak_rss_bytes / 1e6);
    }
}

}  // namespace bench
}  // namespace hqe
