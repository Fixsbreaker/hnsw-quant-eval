#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "hqe/brute_force.h"
#include "hqe/vector_store.h"

namespace hqe {

// Shape of the graph, for debugging and reports.
struct GraphStats {
    size_t nodes = 0;
    int max_level = -1;
    std::vector<size_t> nodes_per_level;  // nodes present on layer 0, 1, ...
    size_t min_degree = 0;    // links per node on the bottom layer
    size_t max_degree = 0;
    double avg_degree = 0;
    size_t reachable = 0;     // bottom-layer nodes reachable from the entry point
    size_t no_in_links = 0;   // bottom-layer nodes that no other node links to
};

struct HnswParams {
    size_t M = 16;                 // links per node (2 * M allowed on the bottom layer)
    size_t ef_construction = 200;  // candidate list size while inserting
    uint64_t seed = 100;           // random generator for node levels
    bool heuristic = true;         // Malkov's neighbour selection; false keeps the M closest
};

// Hierarchical navigable small world graph (Malkov & Yashunin) over the
// vectors of a VectorStore. Graph ids are store ids. The store must outlive
// the index.
class HnswIndex {
public:
    explicit HnswIndex(const VectorStore& store, HnswParams params = {});

    // Inserts one vector that is already in the store.
    void add(uint32_t id);
    // Inserts every vector of the store in id order.
    void build();

    // Approximate k nearest neighbours, sorted by distance.
    // ef is the size of the candidate list (ef >= k, larger is slower and more accurate).
    // Safe to call from several threads at once.
    std::vector<Neighbor> search(const float* query, size_t k, size_t ef) const;

    size_t size() const { return count_; }
    int max_level() const { return max_level_; }
    const HnswParams& params() const { return params_; }
    size_t memory_bytes() const;
    GraphStats stats() const;

    // Distance computations made by search() and add(), for evaluation.
    uint64_t distance_count() const { return distances_.load(std::memory_order_relaxed); }
    void reset_distance_count() { distances_.store(0, std::memory_order_relaxed); }

private:
    static constexpr uint32_t kNone = UINT32_MAX;

    float dist(const float* q, uint32_t id) const;
    int random_level();
    void reserve(size_t n);
    uint32_t greedy_search(const float* q, uint32_t entry, int level) const;
    std::vector<Neighbor> search_layer(const float* q, uint32_t entry, size_t ef, int level) const;
    std::vector<uint32_t> select_neighbors(const std::vector<Neighbor>& sorted, size_t m) const;
    void connect(uint32_t from, uint32_t to, int level);

    bool contains(uint32_t id) const { return id < levels_.size() && levels_[id] >= 0; }
    size_t max_links(int level) const { return level == 0 ? max_links0_ : params_.M; }

    // Links of a node on a layer: [count, id0, id1, ...].
    // Bottom layer uses a fixed slot per node, upper layers are stored per node.
    uint32_t* links(uint32_t id, int level) {
        return level == 0 ? links0_.data() + size_t(id) * (max_links0_ + 1)
                          : upper_[id].data() + size_t(level - 1) * (params_.M + 1);
    }
    const uint32_t* links(uint32_t id, int level) const {
        return const_cast<HnswIndex*>(this)->links(id, level);
    }

    const VectorStore& store_;
    HnswParams params_;
    size_t max_links0_;
    double level_mult_;
    std::mt19937_64 rng_;
    std::vector<uint32_t> links0_;
    std::vector<std::vector<uint32_t>> upper_;
    std::vector<int8_t> levels_;  // -1 for ids not inserted yet
    uint32_t entry_ = kNone;
    int max_level_ = -1;
    size_t count_ = 0;
    mutable std::atomic<uint64_t> distances_{0};
};

}  // namespace hqe
