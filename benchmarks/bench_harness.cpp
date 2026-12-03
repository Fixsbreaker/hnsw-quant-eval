#include "bench_harness.h"

#include <algorithm>
#include <cstring>
#include <ctime>
#include <fstream>
#include <filesystem>
#include <random>
#include <sstream>
#include <thread>
#include <limits>
#include <stdexcept>

#include <pthread.h>
#include <stdlib.h>
#include <sys/utsname.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace hqe {
namespace bench {

namespace {

std::string trim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && s[i] == ' ') ++i;
    return s.substr(i);
}

bool read_file(const std::string& path, std::string* out) {
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    *out = ss.str();
    return true;
}

#if defined(__APPLE__)
std::string sysctl_str(const char* key) {
    size_t len = 0;
    if (sysctlbyname(key, nullptr, &len, nullptr, 0) != 0 || len == 0) return "";
    std::string s(len, '\0');
    if (sysctlbyname(key, s.data(), &len, nullptr, 0) != 0) return "";
    s.resize(std::strlen(s.c_str()));
    return s;
}

int64_t sysctl_int(const char* key) {
    int64_t v = 0;
    size_t len = sizeof(v);
    if (sysctlbyname(key, &v, &len, nullptr, 0) != 0) return 0;
    // some keys are 32-bit
    if (len == sizeof(int32_t)) {
        int32_t v32 = 0;
        std::memcpy(&v32, &v, sizeof(v32));
        return v32;
    }
    return v;
}
#endif

std::string cpu_model() {
#if defined(__APPLE__)
    return sysctl_str("machdep.cpu.brand_string");
#else
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("model name", 0) == 0) return trim(line.substr(line.find(':') + 1));
    return "unknown";
#endif
}

}  // namespace

std::string read_git_commit(const std::string& repo_dir) {
    std::string git = repo_dir + "/.git";
    std::string pointer;
    if (read_file(git, &pointer) && pointer.rfind("gitdir: ", 0) == 0) {
        auto path = std::filesystem::path(trim(pointer.substr(8)));
        git = (path.is_absolute() ? path : std::filesystem::path(repo_dir) / path).string();
    }
    std::string common = git;
    if (read_file(git + "/commondir", &pointer))
        common = (std::filesystem::path(git) / trim(pointer)).lexically_normal().string();
    std::string head;
    if (!read_file(git + "/HEAD", &head)) return "unknown";
    head = trim(head);
    if (head.rfind("ref: ", 0) != 0) return head;  // detached HEAD holds the hash itself
    const std::string ref = head.substr(5);
    std::string hash;
    if (read_file(common + "/" + ref, &hash)) return trim(hash) + " (" + ref + ")";
    // the ref may only be in packed-refs: lines "<hash> <ref>"
    std::ifstream packed(common + "/packed-refs");
    std::string line;
    while (std::getline(packed, line)) {
        const auto sp = line.find(' ');
        if (sp != std::string::npos && trim(line.substr(sp + 1)) == ref)
            return line.substr(0, sp) + " (" + ref + ")";
    }
    return "unknown";
}

RunInfo collect_run_info(const std::string& repo_dir, const std::string& flags, uint64_t seed,
                         const std::string& build_commit) {
    RunInfo r;
    char date[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(date, sizeof(date), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    r.date_utc = date;

    struct utsname u {};
    if (uname(&u) == 0) {
        r.machine = u.machine;
        r.os = std::string(u.sysname) + " " + u.release;
    }
#if defined(__APPLE__)
    const std::string ver = sysctl_str("kern.osproductversion");
    if (!ver.empty()) r.os = "macOS " + ver + " (" + r.os + ")";
    r.translated = sysctl_int("sysctl.proc_translated") == 1;
    r.perf_cores = unsigned(sysctl_int("hw.perflevel0.physicalcpu"));
    r.eff_cores = unsigned(sysctl_int("hw.perflevel1.physicalcpu"));
    r.memory_bytes = uint64_t(sysctl_int("hw.memsize"));
#else
    std::string os_release;
    if (read_file("/etc/os-release", &os_release)) {
        std::istringstream ss(os_release);
        std::string line;
        while (std::getline(ss, line))
            if (line.rfind("PRETTY_NAME=", 0) == 0) r.os = line.substr(12) + " (" + r.os + ")";
    }
    r.memory_bytes = uint64_t(sysconf(_SC_PHYS_PAGES)) * uint64_t(sysconf(_SC_PAGESIZE));
#endif
    r.cpu = cpu_model();
    r.logical_cores = std::thread::hardware_concurrency();
#if defined(__clang__) || defined(__GNUC__)
    r.compiler = __VERSION__;
#else
    r.compiler = "unknown";
#endif
    r.flags = flags;
    r.repo_commit = read_git_commit(repo_dir);
    r.repo_commit_build = build_commit;
    r.seed = seed;
    if (getloadavg(r.load_avg, 3) != 3) r.load_avg[0] = r.load_avg[1] = r.load_avg[2] = -1;
    return r;
}

void prefer_performance_cores() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

void print_run_info(std::FILE* out, const RunInfo& r, const char* p) {
    std::fprintf(out, "%sdate_utc: %s\n", p, r.date_utc.c_str());
    std::fprintf(out, "%smachine: %s%s\n", p, r.machine.c_str(), r.translated ? " (Rosetta 2)" : "");
    std::fprintf(out, "%sos: %s\n", p, r.os.c_str());
    std::fprintf(out, "%scpu: %s\n", p, r.cpu.c_str());
    if (r.perf_cores || r.eff_cores)
        std::fprintf(out, "%scores: %u logical (%u performance + %u efficiency)\n", p,
                     r.logical_cores, r.perf_cores, r.eff_cores);
    else
        std::fprintf(out, "%scores: %u logical\n", p, r.logical_cores);
    std::fprintf(out, "%smemory: %.1f GiB\n", p, double(r.memory_bytes) / (1ull << 30));
    std::fprintf(out, "%scompiler: %s\n", p, r.compiler.c_str());
    std::fprintf(out, "%sflags: %s\n", p, r.flags.c_str());
    std::fprintf(out, "%srepo_commit_at_build: %s\n", p, r.repo_commit_build.c_str());
    std::fprintf(out, "%srepo_commit_at_run: %s\n", p, r.repo_commit.c_str());
    const auto hash = r.repo_commit_build.substr(0, r.repo_commit_build.find("-dirty"));
    if (hash != "unknown" && r.repo_commit.rfind(hash, 0) != 0)
        std::fprintf(out, "%sWARNING: repo HEAD changed after the build, rebuild to measure it\n", p);
    if (r.repo_commit_build.find("-dirty") != std::string::npos)
        std::fprintf(out, "%sbuild_worktree: modified; HEAD alone does not identify these sources\n", p);
    std::fprintf(out, "%sseed: %llu\n", p, static_cast<unsigned long long>(r.seed));
    std::fprintf(out, "%sload_avg_1_5_15m: %.2f %.2f %.2f\n", p, r.load_avg[0], r.load_avg[1],
                 r.load_avg[2]);
}

void validate(const Matrix<float>& queries, const Config& cfg) {
    if (queries.rows == 0 || queries.dim == 0 || cfg.k == 0 || cfg.repeats < 1 ||
        cfg.warmup_passes < 0 || queries.rows > std::numeric_limits<uint32_t>::max() ||
        queries.rows > queries.data.size() / queries.dim)
        throw std::invalid_argument("invalid benchmark data or configuration");
}

std::vector<uint32_t> query_order(size_t n, const Config& cfg) {
    if (n > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("too many queries");
    std::vector<uint32_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = uint32_t(i);
    if (!cfg.shuffle) return order;
    // Own Fisher-Yates: std::shuffle gives different orders in libc++ and
    // libstdc++, mt19937_64 output is fixed by the standard.
    std::mt19937_64 rng(cfg.seed);
    for (size_t i = n; i > 1; --i) {
        const size_t j = size_t(rng() % i);
        std::swap(order[i - 1], order[j]);
    }
    return order;
}

double PassTimes::best() const {
    return seconds.empty() ? 0.0 : *std::min_element(seconds.begin(), seconds.end());
}

double PassTimes::median() const {
    if (seconds.empty()) return 0.0;
    std::vector<double> s = seconds;
    std::sort(s.begin(), s.end());
    const size_t m = s.size() / 2;
    return s.size() % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

PassTimes time_passes(const SearchFn& search, const Matrix<float>& queries, const Config& cfg,
                      Matrix<int32_t>* ids) {
    validate(queries, cfg);
    const std::vector<uint32_t> order = query_order(queries.rows, cfg);
    Matrix<int32_t> out;
    out.rows = queries.rows;
    out.dim = cfg.k;
    out.data.assign(out.rows * out.dim, -1);

    auto pass = [&] {
        for (uint32_t q : order) search(queries.row(q), cfg.k, out.row(q));
    };
    for (int w = 0; w < cfg.warmup_passes; ++w) pass();
    PassTimes t;
    for (int r = 0; r < cfg.repeats; ++r) t.seconds.push_back(time_once(pass));
    if (ids) *ids = std::move(out);
    return t;
}

}  // namespace bench
}  // namespace hqe
