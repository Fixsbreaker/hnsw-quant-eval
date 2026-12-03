#pragma once

#include <cstddef>
#include <cstdint>

namespace hqe {

// Float32 squared L2 and raw inner product. Unaligned input and any dim,
// including zero, are supported. Selection is at build time, without fast-math.
float l2_sqr(const float* a, const float* b, size_t dim);
float inner_product(const float* a, const float* b, size_t dim);
const char* distance_kernel_name();

// Plain reference loops, also available for controlled benchmark comparisons.
float l2_sqr_scalar(const float* a, const float* b, size_t dim);
float inner_product_scalar(const float* a, const float* b, size_t dim);

// Exact distances/products of signed int8 codes, accumulated in int64.
// SIMD implementations periodically widen partial sums to prevent int32 overflow.
// L2 supports dim <= INT64_MAX / 65025; IP <= INT64_MAX / 16384.
// For decoded x = scale * code + offset with the SAME scale/offset for both
// vectors and every coordinate: decoded L2 = scale^2 * l2_sqr_int8(...).
// These code-space kernels are not a per-coordinate SQ8 decoder, nor asymmetric
// float-query/code-base distances. Quantizer integration requires its contract.
int64_t l2_sqr_int8(const int8_t* a, const int8_t* b, size_t dim);
int64_t inner_product_int8(const int8_t* a, const int8_t* b, size_t dim);
int64_t l2_sqr_int8_scalar(const int8_t* a, const int8_t* b, size_t dim);
int64_t inner_product_int8_scalar(const int8_t* a, const int8_t* b, size_t dim);
const char* int8_kernel_name();

// SQ8 ADC for Dias's format: unsigned byte per coordinate, individual scale.
// shifted_query[j] = query[j] - lo[j], result = sum((shifted_query - code*scale)^2).
// The float query is not quantized. Zero scales and arbitrary tails are supported.
float sq8_l2(const float* shifted_query, const float* scale, const uint8_t* code, size_t dim);
float sq8_l2_scalar(const float* shifted_query, const float* scale, const uint8_t* code, size_t dim);
const char* sq8_kernel_name();

}  // namespace hqe
