#include "hqe/hnsw.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>

#include "hqe/distance.h"

namespace hqe {

namespace {

struct Closer {
    bool operator()(const Neighbor& a, const Neighbor& b) const {
        return a.dist < b.dist || (a.dist == b.dist && a.id < b.id);
    }
};
struct Farther {
    bool operator()(const Neighbor& a, const Neighbor& b) const { return Closer()(b, a); }
};

// Per-thread "visited" marks: a node is visited when its tag equals the epoch,
// so clearing between searches is just incrementing the epoch.
struct Visited {
    std::vector<uint32_t> tags;
    uint32_t epoch = 0;

    void start(size_t n) {
        if (tags.size() < n) tags.resize(n, 0);
        if (++epoch == 0) {
            std::fill(tags.begin(), tags.end(), 0);
            epoch = 1;
        }
    }
    bool test_and_set(uint32_t id) {
        if (tags[id] == epoch) return true;
        tags[id] = epoch;
        return false;
    }
};

Visited& visited() {
    thread_local Visited v;
    return v;
}

}  // namespace

HnswIndex::HnswIndex(const VectorStore& store, HnswParams params)
    : store_(store),
      params_(params),
      max_links0_(2 * params.M),
      level_mult_(1.0 / std::log(double(std::max<size_t>(params.M, 2)))),
      rng_(params.seed) {
    if (params_.M < 2) throw std::invalid_argument("M must be at least 2");
    if (params_.ef_construction < params_.M)
        throw std::invalid_argument("ef_construction must be at least M");
}

// Level of a new node: P(level >= l) = M^-l, so each layer has about M times
// fewer nodes than the one below.
int HnswIndex::random_level() {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u = uni(rng_);
    if (u <= 0.0) u = 1e-300;
    return std::min(int(-std::log(u) * level_mult_), 60);
}

void HnswIndex::reserve(size_t n) {
    if (levels_.size() >= n) return;
    links0_.resize(n * (max_links0_ + 1), 0);
    upper_.resize(n);
    levels_.resize(n, -1);
}

uint32_t HnswIndex::greedy_search(const float* q, uint32_t entry, int level) const {
    uint32_t cur = entry;
    float best = dist(q, cur);
    uint64_t computed = 1;
    for (bool moved = true; moved;) {
        moved = false;
        const uint32_t* l = links(cur, level);
        for (uint32_t i = 1; i <= l[0]; ++i) {
            const float d = dist(q, l[i]);
            ++computed;
            if (d < best) {
                best = d;
                cur = l[i];
                moved = true;
            }
        }
    }
    distances_.fetch_add(computed, std::memory_order_relaxed);
    return cur;
}

float HnswIndex::dist(const float* q, uint32_t id) const {
    return l2_sqr(q, store_.get(id), store_.dim());
}

std::vector<Neighbor> HnswIndex::search_layer(const float* q, uint32_t entry, size_t ef,
                                              int level) const {
    Visited& vis = visited();
    vis.start(store_.size());
    uint64_t computed = 1;

    std::priority_queue<Neighbor, std::vector<Neighbor>, Farther> candidates;  // closest on top
    std::priority_queue<Neighbor, std::vector<Neighbor>, Closer> best;         // farthest on top
    const Neighbor start{entry, dist(q, entry)};
    vis.test_and_set(entry);
    candidates.push(start);
    best.push(start);

    while (!candidates.empty()) {
        const Neighbor c = candidates.top();
        if (best.size() >= ef && c.dist > best.top().dist) break;
        candidates.pop();

        const uint32_t* l = links(c.id, level);
        for (uint32_t i = 1; i <= l[0]; ++i) {
            const uint32_t nb = l[i];
            if (vis.test_and_set(nb)) continue;
            const float d = dist(q, nb);
            ++computed;
            if (best.size() < ef || d < best.top().dist) {
                candidates.push({nb, d});
                best.push({nb, d});
                if (best.size() > ef) best.pop();
            }
        }
    }
    distances_.fetch_add(computed, std::memory_order_relaxed);

    std::vector<Neighbor> out(best.size());
    for (size_t i = out.size(); i-- > 0;) {
        out[i] = best.top();
        best.pop();
    }
    return out;
}

std::vector<uint32_t> HnswIndex::select_neighbors(const std::vector<Neighbor>& sorted,
                                                  size_t m) const {
    std::vector<uint32_t> out;
    if (!params_.heuristic) {
        for (size_t i = 0; i < sorted.size() && out.size() < m; ++i) out.push_back(sorted[i].id);
        return out;
    }
    // Keep a candidate only if it is closer to the base point than to every
    // neighbour chosen so far. Links then point in different directions and
    // clusters stay connected to each other (Malkov & Yashunin, algorithm 4).
    const size_t dim = store_.dim();
    uint64_t computed = 0;
    for (const Neighbor& c : sorted) {
        if (out.size() >= m) break;
        const float* cv = store_.get(c.id);
        bool keep = true;
        for (uint32_t r : out) {
            ++computed;
            if (l2_sqr(cv, store_.get(r), dim) < c.dist) {
                keep = false;
                break;
            }
        }
        if (keep) out.push_back(c.id);
    }
    distances_.fetch_add(computed, std::memory_order_relaxed);
    return out;
}

void HnswIndex::connect(uint32_t from, uint32_t to, int level) {
    const size_t limit = max_links(level);
    uint32_t* l = links(from, level);
    if (l[0] < limit) {
        l[++l[0]] = to;
        return;
    }
    // Full: keep the best `limit` of the old links plus the new one.
    const float* base = store_.get(from);
    std::vector<Neighbor> cand;
    cand.reserve(l[0] + 1);
    for (uint32_t i = 1; i <= l[0]; ++i) cand.push_back({l[i], dist(base, l[i])});
    cand.push_back({to, dist(base, to)});
    distances_.fetch_add(cand.size(), std::memory_order_relaxed);
    std::sort(cand.begin(), cand.end(), Closer());
    const std::vector<uint32_t> keep = select_neighbors(cand, limit);
    l[0] = static_cast<uint32_t>(keep.size());
    std::copy(keep.begin(), keep.end(), l + 1);
}

void HnswIndex::add(uint32_t id) {
    if (id >= store_.size()) throw std::out_of_range("id is not in the store");
    reserve(store_.size());
    if (contains(id)) throw std::invalid_argument("id already added");

    const int level = random_level();
    levels_[id] = static_cast<int8_t>(level);
    if (level > 0) upper_[id].assign(size_t(level) * (params_.M + 1), 0);
    ++count_;
    if (entry_ == kNone) {
        entry_ = id;
        max_level_ = level;
        return;
    }

    const float* q = store_.get(id);
    // Above the node's own level only the closest point matters.
    uint32_t ep = entry_;
    for (int l = max_level_; l > level; --l) ep = greedy_search(q, ep, l);

    for (int l = std::min(level, max_level_); l >= 0; --l) {
        const std::vector<Neighbor> found = search_layer(q, ep, params_.ef_construction, l);
        const std::vector<uint32_t> chosen = select_neighbors(found, params_.M);
        uint32_t* own = links(id, l);
        own[0] = static_cast<uint32_t>(chosen.size());
        std::copy(chosen.begin(), chosen.end(), own + 1);
        for (uint32_t n : chosen) connect(n, id, l);
        ep = found.front().id;
    }
    if (level > max_level_) {
        entry_ = id;
        max_level_ = level;
    }
}

void HnswIndex::build() {
    reserve(store_.size());
    for (uint32_t i = 0; i < store_.size(); ++i) add(i);
}

std::vector<Neighbor> HnswIndex::search(const float* query, size_t k, size_t ef) const {
    if (entry_ == kNone || k == 0) return {};
    uint32_t ep = entry_;
    for (int l = max_level_; l > 0; --l) ep = greedy_search(query, ep, l);
    std::vector<Neighbor> out = search_layer(query, ep, std::max(ef, k), 0);
    if (out.size() > k) out.resize(k);
    return out;
}

size_t HnswIndex::memory_bytes() const {
    size_t bytes = links0_.size() * sizeof(uint32_t) + levels_.size() * sizeof(int8_t);
    for (const auto& u : upper_) bytes += u.capacity() * sizeof(uint32_t) + sizeof(u);
    return bytes;
}

GraphStats HnswIndex::stats() const {
    GraphStats st;
    if (entry_ == kNone) return st;
    const size_t cap = levels_.size();
    st.max_level = max_level_;
    st.nodes_per_level.assign(size_t(max_level_) + 1, 0);
    std::vector<uint8_t> has_in(cap, 0);
    size_t edges = 0;
    st.min_degree = SIZE_MAX;
    for (uint32_t id = 0; id < cap; ++id) {
        if (!contains(id)) continue;
        for (int l = 0; l <= levels_[id]; ++l) ++st.nodes_per_level[size_t(l)];
        const uint32_t* l = links(id, 0);
        ++st.nodes;
        edges += l[0];
        st.min_degree = std::min<size_t>(st.min_degree, l[0]);
        st.max_degree = std::max<size_t>(st.max_degree, l[0]);
        for (uint32_t i = 1; i <= l[0]; ++i) has_in[l[i]] = 1;
    }
    st.avg_degree = double(edges) / double(st.nodes);
    for (uint32_t id = 0; id < cap; ++id)
        if (contains(id) && !has_in[id]) ++st.no_in_links;

    // Breadth-first search from the entry point.
    std::vector<uint8_t> seen(cap, 0);
    std::vector<uint32_t> queue{entry_};
    seen[entry_] = 1;
    for (size_t head = 0; head < queue.size(); ++head) {
        const uint32_t* l = links(queue[head], 0);
        for (uint32_t i = 1; i <= l[0]; ++i)
            if (!seen[l[i]]) {
                seen[l[i]] = 1;
                queue.push_back(l[i]);
            }
    }
    st.reachable = queue.size();
    return st;
}

}  // namespace hqe
