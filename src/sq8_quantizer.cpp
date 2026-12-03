#include "hqe/sq8_quantizer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hqe {

namespace {

class SQ8Computer final : public DistanceComputer {
public:
    SQ8Computer(const float* q, const std::vector<float>& lo, const std::vector<float>& scale)
        : qm_(q, q + lo.size()), scale_(scale) {
        // (q - x_hat) = (q - lo) - code * scale, so lo is folded into the query once
        for (size_t j = 0; j < qm_.size(); ++j) qm_[j] -= lo[j];
    }

    float operator()(const uint8_t* code) const override {
        float sum = 0.0f;
        for (size_t j = 0; j < qm_.size(); ++j) {
            const float d = qm_[j] - float(code[j]) * scale_[j];
            sum += d * d;
        }
        return sum;
    }

private:
    std::vector<float> qm_;
    const std::vector<float>& scale_;
};

}  // namespace

SQ8Quantizer::SQ8Quantizer(size_t dim, SQ8Bounds bounds, double quantile)
    : dim_(dim), bounds_(bounds), quantile_(quantile) {
    if (dim == 0) throw std::invalid_argument("dim must be positive");
    if (!(quantile >= 0.0 && quantile < 0.5)) throw std::invalid_argument("quantile must be in [0, 0.5)");
}

void SQ8Quantizer::train(const float* data, size_t n) {
    if (n == 0) throw std::invalid_argument("empty training set");
    std::vector<float> lo(dim_), hi(dim_);
    if (bounds_ == SQ8Bounds::MinMax) {
        std::copy_n(data, dim_, lo.begin());
        std::copy_n(data, dim_, hi.begin());
        for (size_t i = 1; i < n; ++i) {
            const float* x = data + i * dim_;
            for (size_t j = 0; j < dim_; ++j) {
                lo[j] = std::min(lo[j], x[j]);
                hi[j] = std::max(hi[j], x[j]);
            }
        }
    } else {
        // nearest-rank quantiles, one column at a time
        const size_t ilo = size_t(std::floor(quantile_ * double(n - 1)));
        const size_t ihi = size_t(std::ceil((1.0 - quantile_) * double(n - 1)));
        std::vector<float> col(n);
        for (size_t j = 0; j < dim_; ++j) {
            for (size_t i = 0; i < n; ++i) col[i] = data[i * dim_ + j];
            std::nth_element(col.begin(), col.begin() + ilo, col.end());
            lo[j] = col[ilo];
            std::nth_element(col.begin(), col.begin() + ihi, col.end());
            hi[j] = col[ihi];
        }
    }
    set_bounds(lo, hi);
}

void SQ8Quantizer::set_bounds(const std::vector<float>& lo, const std::vector<float>& hi) {
    if (lo.size() != dim_ || hi.size() != dim_) throw std::invalid_argument("bounds size mismatch");
    lo_ = lo;
    hi_ = hi;
    scale_.assign(dim_, 0.0f);
    inv_scale_.assign(dim_, 0.0f);
    for (size_t j = 0; j < dim_; ++j) {
        if (hi_[j] < lo_[j]) throw std::invalid_argument("hi < lo");
        // a constant dimension keeps scale 0: every code is 0 and decodes to lo
        if (hi_[j] > lo_[j]) {
            scale_[j] = (hi_[j] - lo_[j]) / 255.0f;
            inv_scale_[j] = 1.0f / scale_[j];
        }
    }
    trained_ = true;
}

void SQ8Quantizer::encode(const float* x, uint8_t* code) const {
    if (!trained_) throw std::logic_error("quantizer is not trained");
    for (size_t j = 0; j < dim_; ++j) {
        const float v = std::round((x[j] - lo_[j]) * inv_scale_[j]);
        code[j] = uint8_t(std::clamp(v, 0.0f, 255.0f));
    }
}

void SQ8Quantizer::decode(const uint8_t* code, float* x) const {
    if (!trained_) throw std::logic_error("quantizer is not trained");
    for (size_t j = 0; j < dim_; ++j) x[j] = lo_[j] + float(code[j]) * scale_[j];
}

std::unique_ptr<DistanceComputer> SQ8Quantizer::distance_computer(const float* query) const {
    if (!trained_) throw std::logic_error("quantizer is not trained");
    return std::make_unique<SQ8Computer>(query, lo_, scale_);
}

size_t SQ8Quantizer::count_clamped(const float* x) const {
    size_t c = 0;
    for (size_t j = 0; j < dim_; ++j) c += (x[j] < lo_[j] || x[j] > hi_[j]);
    return c;
}

}  // namespace hqe
