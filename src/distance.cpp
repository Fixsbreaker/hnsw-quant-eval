#include "hqe/distance.h"
#include "distance_kernels.h"

namespace hqe {
float l2_sqr(const float* a, const float* b, size_t dim) {
#if defined(HQE_SCALAR_ONLY)
    return l2_sqr_scalar(a, b, dim);
#else
    return simd::l2_sqr(a, b, dim);
#endif
}
float inner_product(const float* a, const float* b, size_t dim) {
#if defined(HQE_SCALAR_ONLY)
    return inner_product_scalar(a, b, dim);
#else
    return simd::inner_product(a, b, dim);
#endif
}
const char* distance_kernel_name() { return simd::kernel_name(); }
float l2_sqr_scalar(const float* a, const float* b, size_t dim) {
    float sum = 0;
    for (size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}
float inner_product_scalar(const float* a, const float* b, size_t dim) {
    float sum = 0;
    for (size_t i = 0; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}
}  // namespace hqe
