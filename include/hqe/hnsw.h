#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hqe/brute_force.h"
#include "hqe/vector_store.h"

namespace hqe {

// Shape of the graph, for debugging and reports.
struct GraphStats {
    size_t nodes = 0;
    size_t min_degree = 0;    // links per node on the bottom layer
    size_t max_degree = 0;
    double avg_degree = 0;
    size_t reachable = 0;     // nodes reachable from the entry point
    size_t no_in_links = 0;   // nodes that no other node links to
};

struct HnswParams {
    size_t M = 16;                 // links per node (2 * M allowed on the bottom layer)
    size_t ef_construction = 200;  // candidate list size while inserting
};

// Proximity graph index over the vectors of a VectorStore (Malkov & Yashunin).
// Graph ids are store ids. The store must outlive the index.
class HnswIndex {
public:
    explicit HnswIndex(const VectorStore& store, HnswParams params = {});

    // Inserts one vector that is already in the store.
    void add(uint32_t id);
    // Inserts every vector of the store in id order.
    void build();

    // Approximate k nearest neighbours, sorted by distance.
    // ef is the size of the candidate list (ef >= k, larger is slower and more accurate).
    std::vector<Neighbor> search(const float* query, size_t k, size_t ef) const;

    size_t size() const { return count_; }
    const HnswParams& params() const { return params_; }
    size_t memory_bytes() const;
    GraphStats stats() const;

    // Distance computations made by search() and add(), for evaluation.
    uint64_t distance_count() const { return distances_.load(std::memory_order_relaxed); }
    void reset_distance_count() { distances_.store(0, std::memory_order_relaxed); }

private:
    static constexpr uint32_t kNone = UINT32_MAX;

    float dist(const float* q, uint32_t id) const;
    std::vector<Neighbor> search_layer(const float* q, uint32_t entry, size_t ef) const;
    bool contains(uint32_t id) const { return id == entry_ || (id < capacity() && links(id)[0] > 0); }
    size_t capacity() const { return links0_.size() / (max_links0_ + 1); }
    std::vector<uint32_t> select_neighbors(const std::vector<Neighbor>& sorted, size_t m) const;
    void connect(uint32_t from, uint32_t to);

    // Bottom layer links: [count, id0, id1, ...] in a fixed slot per node.
    uint32_t* links(uint32_t id) { return links0_.data() + size_t(id) * (max_links0_ + 1); }
    const uint32_t* links(uint32_t id) const {
        return links0_.data() + size_t(id) * (max_links0_ + 1);
    }

    const VectorStore& store_;
    HnswParams params_;
    size_t max_links0_;
    std::vector<uint32_t> links0_;
    uint32_t entry_ = kNone;
    size_t count_ = 0;
    mutable std::atomic<uint64_t> distances_{0};
};

}  // namespace hqe
