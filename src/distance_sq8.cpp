#include "hqe/distance.h"

#if !defined(HQE_SCALAR_ONLY) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define HQE_SQ8_AVX2 1
#elif !defined(HQE_SCALAR_ONLY) && defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define HQE_SQ8_NEON 1
#endif

namespace hqe {

float sq8_l2_scalar(const float* q, const float* scale, const uint8_t* code, size_t dim) {
    float sum = 0;
    for (size_t i = 0; i < dim; ++i) {
        const float d = q[i] - float(code[i]) * scale[i];
        sum += d * d;
    }
    return sum;
}

float sq8_l2(const float* q, const float* scale, const uint8_t* code, size_t dim) {
    size_t i = 0;
    float sum = 0;
#if defined(HQE_SQ8_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (; i + 32 <= dim; i += 32) {
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i))));
        const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i + 8))));
        const __m256 c2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i + 16))));
        const __m256 c3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i + 24))));
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(q + i), _mm256_mul_ps(c0, _mm256_loadu_ps(scale + i)));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(q + i + 8), _mm256_mul_ps(c1, _mm256_loadu_ps(scale + i + 8)));
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(q + i + 16), _mm256_mul_ps(c2, _mm256_loadu_ps(scale + i + 16)));
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(q + i + 24), _mm256_mul_ps(c3, _mm256_loadu_ps(scale + i + 24)));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2);
        s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    const __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_movehdup_ps(h));
    sum = _mm_cvtss_f32(h);
#elif defined(HQE_SQ8_NEON)
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    for (; i + 16 <= dim; i += 16) {
        const uint8x16_t c = vld1q_u8(code + i);
        const uint16x8_t lo = vmovl_u8(vget_low_u8(c)), hi = vmovl_u8(vget_high_u8(c));
        const float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo)));
        const float32x4_t c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo)));
        const float32x4_t c2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)));
        const float32x4_t c3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi)));
        const float32x4_t d0 = vsubq_f32(vld1q_f32(q + i), vmulq_f32(c0, vld1q_f32(scale + i)));
        const float32x4_t d1 = vsubq_f32(vld1q_f32(q + i + 4), vmulq_f32(c1, vld1q_f32(scale + i + 4)));
        const float32x4_t d2 = vsubq_f32(vld1q_f32(q + i + 8), vmulq_f32(c2, vld1q_f32(scale + i + 8)));
        const float32x4_t d3 = vsubq_f32(vld1q_f32(q + i + 12), vmulq_f32(c3, vld1q_f32(scale + i + 12)));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
        s2 = vfmaq_f32(s2, d2, d2);
        s3 = vfmaq_f32(s3, d3, d3);
    }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
    for (; i < dim; ++i) {
        const float d = q[i] - float(code[i]) * scale[i];
        sum += d * d;
    }
    return sum;
}

const char* sq8_kernel_name() {
#if defined(HQE_SQ8_AVX2)
    return "avx2+fma";
#elif defined(HQE_SQ8_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

}  // namespace hqe
