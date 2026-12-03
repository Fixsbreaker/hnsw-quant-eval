#include "hqe/distance.h"

#include <algorithm>

#if !defined(HQE_SCALAR_ONLY) && defined(__AVX2__)
#include <immintrin.h>
#define HQE_INT8_AVX2 1
#elif !defined(HQE_SCALAR_ONLY) && defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define HQE_INT8_NEON 1
#endif

namespace hqe {

int64_t l2_sqr_int8_scalar(const int8_t* a, const int8_t* b, size_t dim) {
    int64_t sum = 0;
    for (size_t i = 0; i < dim; ++i) {
        const int d = int(a[i]) - int(b[i]);
        sum += d * d;
    }
    return sum;
}

int64_t inner_product_int8_scalar(const int8_t* a, const int8_t* b, size_t dim) {
    int64_t sum = 0;
    for (size_t i = 0; i < dim; ++i) sum += int(a[i]) * int(b[i]);
    return sum;
}

namespace {

// Each int32 SIMD lane is reduced after at most 4096 input elements.
// Even the largest L2 term (255^2) cannot overflow a signed lane in a block.
template <bool L2>
int64_t code_distance(const int8_t* a, const int8_t* b, size_t dim) {
    int64_t total = 0;
    size_t i = 0;
#if defined(HQE_INT8_AVX2)
    while (dim - i >= 16) {
        const size_t end = i + std::min<size_t>((dim - i) / 16 * 16, 4096);
        __m256i sum = _mm256_setzero_si256();
        for (; i < end; i += 16) {
            const __m256i x = _mm256_cvtepi8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
            const __m256i y = _mm256_cvtepi8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
            if constexpr (L2) {
                const __m256i d = _mm256_sub_epi16(x, y);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(d, d));
            } else {
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, y));
            }
        }
        int32_t lanes[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), sum);
        for (int32_t lane : lanes) total += int64_t(lane);
    }
#elif defined(HQE_INT8_NEON)
    while (dim - i >= 16) {
        const size_t end = i + std::min<size_t>((dim - i) / 16 * 16, 4096);
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
        for (; i < end; i += 16) {
            const int8x16_t x = vld1q_s8(a + i), y = vld1q_s8(b + i);
            int16x8_t lo = vmovl_s8(vget_low_s8(x));
            int16x8_t hi = vmovl_s8(vget_high_s8(x));
            int16x8_t blo = vmovl_s8(vget_low_s8(y));
            int16x8_t bhi = vmovl_s8(vget_high_s8(y));
            if constexpr (L2) {
                lo = vsubq_s16(lo, blo);
                hi = vsubq_s16(hi, bhi);
                blo = lo;
                bhi = hi;
            }
            s0 = vmlal_s16(s0, vget_low_s16(lo), vget_low_s16(blo));
            s1 = vmlal_s16(s1, vget_high_s16(lo), vget_high_s16(blo));
            s2 = vmlal_s16(s2, vget_low_s16(hi), vget_low_s16(bhi));
            s3 = vmlal_s16(s3, vget_high_s16(hi), vget_high_s16(bhi));
        }
        total += vaddlvq_s32(s0) + vaddlvq_s32(s1) + vaddlvq_s32(s2) + vaddlvq_s32(s3);
    }
#endif
    for (; i < dim; ++i) {
        if constexpr (L2) {
            const int d = int(a[i]) - int(b[i]);
            total += d * d;
        } else {
            total += int(a[i]) * int(b[i]);
        }
    }
    return total;
}

}  // namespace

int64_t l2_sqr_int8(const int8_t* a, const int8_t* b, size_t dim) {
    return code_distance<true>(a, b, dim);
}
int64_t inner_product_int8(const int8_t* a, const int8_t* b, size_t dim) {
    return code_distance<false>(a, b, dim);
}
const char* int8_kernel_name() {
#if defined(HQE_INT8_AVX2)
    return "avx2";
#elif defined(HQE_INT8_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

}  // namespace hqe
