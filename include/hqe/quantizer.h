// Adapted from Dias 2.zip, weeks 2-3.
#pragma once
// Compression layer interface, proposal for agreement with Alnur (index side).
// Lives next to hqe/vector_store.h and hqe/brute_force.h in the repo.
//
// Rules:
//  * every compressed vector is a fixed number of bytes (code_size)
//  * the index never decodes vectors on the hot path: it asks the quantizer for a
//    DistanceComputer bound to one query and calls it on codes
//    (SQ8 -> int8 kernels from Syrym, PQ -> ADC table lookups)
//  * float32 is also a "quantizer" (FlatQuantizer), so HNSW has a single code path
//    and the three schemes are compared on identical index code

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "hqe/brute_force.h"  // Neighbor

namespace hqe {

// Distance from one fixed query to encoded vectors. Not thread safe:
// create one per query / per thread.
class DistanceComputer {
public:
    virtual ~DistanceComputer() = default;
    virtual float operator()(const uint8_t* code) const = 0;
};

class Quantizer {
public:
    virtual ~Quantizer() = default;

    virtual size_t dim() const = 0;
    virtual size_t code_size() const = 0;  // bytes per vector

    // SQ: per-dimension ranges; PQ: codebooks (trained in FAISS, loaded here).
    virtual bool is_trained() const = 0;
    virtual void train(const float* data, size_t n) = 0;

    virtual void encode(const float* x, uint8_t* code) const = 0;
    virtual void decode(const uint8_t* code, float* x) const = 0;

    // Squared L2 from query to every code passed in later.
    virtual std::unique_ptr<DistanceComputer> distance_computer(const float* query) const = 0;
};

// Contiguous encoded vectors; ids are dense like in VectorStore.
class CodeStore {
public:
    explicit CodeStore(const Quantizer& q) : q_(q), code_size_(q.code_size()) {}

    uint32_t add(const float* x) {
        if (!q_.is_trained()) throw std::logic_error("quantizer is not trained");
        codes_.resize(codes_.size() + code_size_);
        q_.encode(x, codes_.data() + codes_.size() - code_size_);
        return static_cast<uint32_t>(size() - 1);
    }
    void add_batch(const float* x, size_t n) {
        codes_.reserve(codes_.size() + n * code_size_);
        for (size_t i = 0; i < n; ++i) add(x + i * q_.dim());
    }

    const uint8_t* code(uint32_t id) const { return codes_.data() + size_t(id) * code_size_; }
    size_t size() const { return codes_.size() / code_size_; }
    size_t memory_bytes() const { return codes_.size(); }
    const Quantizer& quantizer() const { return q_; }

private:
    const Quantizer& q_;
    size_t code_size_;
    std::vector<uint8_t> codes_;
};

// Exact scan over codes: the "brute force with compression" used to measure
// accuracy loss of a scheme before it goes into the graph.
std::vector<Neighbor> search_codes(const CodeStore& store, const float* query, size_t k);

}  // namespace hqe
