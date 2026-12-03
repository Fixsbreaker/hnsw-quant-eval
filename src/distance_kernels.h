// Float kernels adapted from Syrym.zip, weeks 3-4.
#pragma once

// Hand-written squared L2 kernels for float32 vectors.
//
// The kernel is chosen at compile time from the target macros:
//   __AVX512F__            -> l2_sqr_avx512 (16 floats per register)
//   __AVX2__ && __FMA__    -> l2_sqr_avx2   (8 floats per register)
//   __ARM_NEON (aarch64)   -> l2_sqr_neon   (4 floats per register)
// All SIMD kernels use several independent accumulators (see each kernel).
//   otherwise              -> l2_sqr_scalar
// Build with -march=native (x86) or plain -O3 (arm64 always has NEON).
//
// No alignment is required: all loads are unaligned loads, which cost the
// same as aligned ones on current CPUs when the data happens to be aligned.
// Any dim works, the tail is handled separately.

#include <cstddef>

#if !defined(HQE_SCALAR_ONLY) && (defined(__AVX512F__) || defined(__AVX2__))
#include <immintrin.h>
#endif
#if !defined(HQE_SCALAR_ONLY) && defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace hqe {
namespace simd {

// Portable version with 4 independent sums (no SIMD intrinsics).
inline float l2_sqr_scalar(const float* a, const float* b, size_t dim) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float d0 = a[i] - b[i], d1 = a[i + 1] - b[i + 1];
        const float d2 = a[i + 2] - b[i + 2], d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        s0 += d * d;
    }
    return (s0 + s1) + (s2 + s3);
}

#if !defined(HQE_SCALAR_ONLY) && defined(__ARM_NEON) && defined(__aarch64__)
#define HQE_SIMD_HAS_NEON 1

// 8 accumulators x 4 lanes = 32 floats per iteration. Apple cores have 4 FMA
// pipes with ~4 cycles latency, so 4 accumulators leave them half idle when the
// data is in cache (measured in week 4: 768d in L1/L2 52 -> 44 ns).
inline float l2_sqr_neon(const float* a, const float* b, size_t dim) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    float32x4_t s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        const float32x4_t d2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        const float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        const float32x4_t d4 = vsubq_f32(vld1q_f32(a + i + 16), vld1q_f32(b + i + 16));
        const float32x4_t d5 = vsubq_f32(vld1q_f32(a + i + 20), vld1q_f32(b + i + 20));
        const float32x4_t d6 = vsubq_f32(vld1q_f32(a + i + 24), vld1q_f32(b + i + 24));
        const float32x4_t d7 = vsubq_f32(vld1q_f32(a + i + 28), vld1q_f32(b + i + 28));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
        s2 = vfmaq_f32(s2, d2, d2);
        s3 = vfmaq_f32(s3, d3, d3);
        s4 = vfmaq_f32(s4, d4, d4);
        s5 = vfmaq_f32(s5, d5, d5);
        s6 = vfmaq_f32(s6, d6, d6);
        s7 = vfmaq_f32(s7, d7, d7);
    }
    for (; i + 4 <= dim; i += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        s0 = vfmaq_f32(s0, d, d);
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    s4 = vaddq_f32(vaddq_f32(s4, s5), vaddq_f32(s6, s7));
    float sum = vaddvq_f32(vaddq_f32(s0, s4));
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}
#endif

#if !defined(HQE_SCALAR_ONLY) && defined(__AVX2__) && defined(__FMA__)
#define HQE_SIMD_HAS_AVX2 1

inline float hsum256(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// 4 accumulators x 8 lanes = 32 floats per iteration. Two loads per FMA, and
// x86 cores do at most 2 loads per cycle, so more accumulators should not help.
inline float l2_sqr_avx2(const float* a, const float* b, size_t dim) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2);
        s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    for (; i + 8 <= dim; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(d, d, s0);
    }
    float sum = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}
#endif

#if !defined(HQE_SCALAR_ONLY) && defined(__AVX512F__)
#define HQE_SIMD_HAS_AVX512 1

// 4 accumulators x 16 lanes = 64 floats per iteration, masked load for the tail.
inline float l2_sqr_avx512(const float* a, const float* b, size_t dim) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 64 <= dim; i += 64) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32));
        const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2);
        s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    for (; i + 16 <= dim; i += 16) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    if (i < dim) {
        // Masked lanes are loaded as zero, so they add nothing.
        const __mmask16 m = static_cast<__mmask16>((1u << (dim - i)) - 1);
        const __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i));
        s1 = _mm512_fmadd_ps(d, d, s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}
#endif

// The kernel chosen for this build.
inline float l2_sqr(const float* a, const float* b, size_t dim) {
#if defined(HQE_SIMD_HAS_AVX512)
    return l2_sqr_avx512(a, b, dim);
#elif defined(HQE_SIMD_HAS_AVX2)
    return l2_sqr_avx2(a, b, dim);
#elif defined(HQE_SIMD_HAS_NEON)
    return l2_sqr_neon(a, b, dim);
#else
    return l2_sqr_scalar(a, b, dim);
#endif
}

// Name of the kernel l2_sqr() uses in this build.
inline const char* kernel_name() {
#if defined(HQE_SIMD_HAS_AVX512)
    return "avx512";
#elif defined(HQE_SIMD_HAS_AVX2)
    return "avx2+fma";
#elif defined(HQE_SIMD_HAS_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

}  // namespace simd
}  // namespace hqe



// Hand-written inner product kernels for float32 vectors, same structure as
// the L2 kernels in week3/simd_l2.h (which this header includes, so one
// include gives both). Selection is at compile time by the same macros.

#include <cstddef>



namespace hqe {
namespace simd {

// Portable version with 4 independent sums.
inline float inner_product_scalar(const float* a, const float* b, size_t dim) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < dim; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

#if defined(HQE_SIMD_HAS_NEON)
// 8 accumulators, as in l2_sqr_neon.
inline float inner_product_neon(const float* a, const float* b, size_t dim) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    float32x4_t s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        s4 = vfmaq_f32(s4, vld1q_f32(a + i + 16), vld1q_f32(b + i + 16));
        s5 = vfmaq_f32(s5, vld1q_f32(a + i + 20), vld1q_f32(b + i + 20));
        s6 = vfmaq_f32(s6, vld1q_f32(a + i + 24), vld1q_f32(b + i + 24));
        s7 = vfmaq_f32(s7, vld1q_f32(a + i + 28), vld1q_f32(b + i + 28));
    }
    for (; i + 4 <= dim; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    s4 = vaddq_f32(vaddq_f32(s4, s5), vaddq_f32(s6, s7));
    float sum = vaddvq_f32(vaddq_f32(s0, s4));
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}
#endif

#if defined(HQE_SIMD_HAS_AVX2)
inline float inner_product_avx2(const float* a, const float* b, size_t dim) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= dim; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float sum = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}
#endif

#if defined(HQE_SIMD_HAS_AVX512)
inline float inner_product_avx512(const float* a, const float* b, size_t dim) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 64 <= dim; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    for (; i + 16 <= dim; i += 16)
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    if (i < dim) {
        const __mmask16 m = static_cast<__mmask16>((1u << (dim - i)) - 1);
        s1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i), s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}
#endif

// The kernel chosen for this build (kernel_name() reports it, same as for L2).
inline float inner_product(const float* a, const float* b, size_t dim) {
#if defined(HQE_SIMD_HAS_AVX512)
    return inner_product_avx512(a, b, dim);
#elif defined(HQE_SIMD_HAS_AVX2)
    return inner_product_avx2(a, b, dim);
#elif defined(HQE_SIMD_HAS_NEON)
    return inner_product_neon(a, b, dim);
#else
    return inner_product_scalar(a, b, dim);
#endif
}

}  // namespace simd
}  // namespace hqe
