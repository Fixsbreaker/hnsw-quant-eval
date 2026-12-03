// Adapted from Dias 2.zip, weeks 2-3.
#pragma once
// Scalar quantization to 8 bits per coordinate (SQ8).
//
// Every dimension j gets its own range [lo_j, hi_j], split into 256 levels:
//   scale_j = (hi_j - lo_j) / 255
//   code_j  = clamp(round((x_j - lo_j) / scale_j), 0, 255)
//   x_hat_j = lo_j + code_j * scale_j
// code_size = dim bytes, 4x smaller than float32.
//
// The range comes from the training sample, two strategies:
//   MinMax   - lo/hi are the min/max of the sample, nothing is clipped on it
//   Quantile - lo/hi are the q and 1-q quantiles (e.g. 0.1% / 99.9%), outliers
//              are clamped to the edge level, the step for the rest is finer

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "hqe/quantizer.h"  // from ../week2

namespace hqe {

enum class SQ8Bounds { MinMax, Quantile };

class SQ8Quantizer final : public Quantizer {
public:
    // quantile is only used with SQ8Bounds::Quantile, must be in [0, 0.5).
    explicit SQ8Quantizer(size_t dim, SQ8Bounds bounds = SQ8Bounds::MinMax,
                          double quantile = 0.001);

    size_t dim() const override { return dim_; }
    size_t code_size() const override { return dim_; }
    bool is_trained() const override { return trained_; }

    // Computes lo/hi per dimension from n row-major vectors.
    void train(const float* data, size_t n) override;
    // Sets the ranges directly (e.g. loaded from a file).
    void set_bounds(const std::vector<float>& lo, const std::vector<float>& hi);

    void encode(const float* x, uint8_t* code) const override;
    void decode(const uint8_t* code, float* x) const override;

    // SIMD squared L2 between a float query and a uint8 code, with
    // per-coordinate scales; no decoded vector allocation on the hot path.
    std::unique_ptr<DistanceComputer> distance_computer(const float* query) const override;

    // Number of coordinates of x that fall outside [lo, hi] and get clamped.
    size_t count_clamped(const float* x) const;

    SQ8Bounds bounds() const { return bounds_; }
    double quantile() const { return quantile_; }
    const std::vector<float>& lo() const { return lo_; }
    const std::vector<float>& hi() const { return hi_; }
    const std::vector<float>& scale() const { return scale_; }

private:
    size_t dim_;
    SQ8Bounds bounds_;
    double quantile_;
    bool trained_ = false;
    std::vector<float> lo_, hi_, scale_, inv_scale_;
};

}  // namespace hqe
