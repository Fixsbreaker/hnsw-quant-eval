#pragma once
// float32 baseline in the Quantizer interface: the code is the raw floats.

#include <cstring>

#include "hqe/quantizer.h"
#include "hqe/distance.h"

namespace hqe {

class FlatQuantizer final : public Quantizer {
public:
    explicit FlatQuantizer(size_t dim) : dim_(dim) {}

    size_t dim() const override { return dim_; }
    size_t code_size() const override { return dim_ * sizeof(float); }
    bool is_trained() const override { return true; }
    void train(const float*, size_t) override {}

    void encode(const float* x, uint8_t* code) const override { std::memcpy(code, x, code_size()); }
    void decode(const uint8_t* code, float* x) const override { std::memcpy(x, code, code_size()); }

    std::unique_ptr<DistanceComputer> distance_computer(const float* query) const override {
        return std::make_unique<Computer>(query, dim_);
    }

private:
    class Computer final : public DistanceComputer {
    public:
        Computer(const float* q, size_t dim) : q_(q, q + dim) {}
        float operator()(const uint8_t* code) const override {
            // codes are stored in a byte vector, copy to stay alignment-safe
            float buf[1024];
            const size_t dim = q_.size();
            if (dim > 1024) throw std::length_error("dim too large");
            std::memcpy(buf, code, dim * sizeof(float));
            return l2_sqr(q_.data(), buf, dim);
        }

    private:
        std::vector<float> q_;
    };

    size_t dim_;
};

}  // namespace hqe
