#pragma once

#include <stdint.h>

extern "C" {

void dl_tie728_s16_max_pool2d_hwc1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_max_pool2d_22c1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_max_pool2d_hwc1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_max_pool2d_22c1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);

void dl_tie728_s16_avg_pool2d_hwc1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_avg_pool2d_22c1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_avg_pool2d_hwc1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_avg_pool2d_22c1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);

void dl_tie728_s16_avg_pool2d_hwc_sum(uint32_t *scratch_ptr, int16_t *input_ptr, void *args_ptr);

void dl_tie728_s16_relu_11c(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_relu_11c(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);

void dl_tie728_s16_prelu_11c(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_prelu_11c(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);

/* Int8 API */

void dl_tie728_s8_max_pool2d_22c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_max_pool2d_22c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);

void dl_tie728_s8_max_pool2d_hwc1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_max_pool2d_hwc1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);

void dl_tie728_s8_avg_pool2d_22c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_avg_pool2d_22c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);

void dl_tie728_s8_avg_pool2d_hwc1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_avg_pool2d_hwc1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);

void dl_tie728_s8_avg_pool2d_hwc_sum(int32_t *buffer_ptr, int8_t *input_ptr, void *args_ptr);

void dl_tie728_s8_relu_11c(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_relu_11c(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);

void dl_tie728_s8_prelu_11c(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_prelu_11c(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);

void dl_tie728_s8_resize_nearest_2x2_c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_resize_nearest_c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_resize_nearest_2x2_c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_resize_nearest_c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);

void dl_tie728_s8_s8_requantize_linear(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_s16_requantize_linear(int8_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_s16_requantize_linear(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_s8_requantize_linear(int16_t *output_ptr, int8_t *input_ptr, void *args_ptr);

/* Native row-major A[M,K] x B[K,N] MatMul kernels. */
void dl_tie728_s8_matmul_kn(const void *args);
void dl_tie728_s16_matmul_kn(const void *args);
void dl_tie728_s8_unaligned_matmul_kn(const void *args);
void dl_tie728_s16_unaligned_matmul_kn(const void *args);

void dl_tie728_dotprod_i8k8o16(
    int16_t *output_ptr, int8_t *input0_ptr, int8_t *input1_ptr, int shift, int n, int64_t *rounding_offset);
void dl_tie728_mat_vecs_i8k8o16(const void *args);
void dl_tie728_dotprod_i16k16o16(
    int16_t *output_ptr, int16_t *input0_ptr, int16_t *input1_ptr, int shift, int n, int64_t *rounding_offset);
void dl_tie728_dotprod_f32(float *output_ptr, float *input0_ptr, float *input1_ptr, int n);

void dl_tie728_vsmul_s16f32(int16_t *input, float *scale, int n);

void dl_tie728_vsmul_s8f32(int8_t *input, float *scale, int n);

int32_t dl_tie728_reduce_l2_s8_aligned(int8_t *input, int32_t size);
int64_t dl_tie728_reduce_l2_s16_aligned(int16_t *input, int32_t size);
int8_t dl_tie728_reduce_max_s8_aligned(int8_t *input, int32_t size);
int16_t dl_tie728_reduce_max_s16_aligned(int16_t *input, int32_t size);
int8_t dl_tie728_reduce_min_s8_aligned(int8_t *input, int32_t size);
int16_t dl_tie728_reduce_min_s16_aligned(int16_t *input, int32_t size);
int8_t dl_tie728_reduce_abs_max_s8_aligned(int8_t *input, int32_t size);
int16_t dl_tie728_reduce_abs_max_s16_aligned(int16_t *input, int32_t size);
int32_t dl_tie728_reduce_sum_s8_aligned(int8_t *input, int32_t size);
int64_t dl_tie728_reduce_sum_s16_aligned(int16_t *input, int32_t size);
int32_t dl_tie728_reduce_l1_s8_aligned(int8_t *input, int32_t size);
int64_t dl_tie728_reduce_l1_s16_aligned(int16_t *input, int32_t size);

void dl_tie728_rmsnorm_s8(int8_t *output, int8_t *input, float *scale, float *rms, int n);
void dl_tie728_rmsnorm_s16(int16_t *output, int16_t *input, float *scale, float *rms, int n);

/* LUT API */
void dl_tie728_s8_lut(int8_t *output, int8_t *input, int32_t n_16, int8_t *table);
void dl_tie728_s16_lut_nearest_neighbor(int16_t *output, int16_t *input, int32_t n_8, int16_t *table, int32_t shift);

/* INT8 transpose kernels.
 *   dl_tie728_s8_transpose: N×M byte matrix, N%8==0, M%16==0.
 *   dl_tie728_block_transpose: N×M grid of K-byte blocks, any K>=1.
 */
void dl_tie728_s8_transpose(int8_t *output, const int8_t *input, int N, int M);
void dl_tie728_block_transpose(int8_t *output, const int8_t *input, int N, int M, int K);

/* INT16 transpose kernels.
 *   dl_tie728_s16_transpose: N×M int16 matrix, N%8==0, M%8==0.
 *   dl_tie728_s16_block_transpose: N×M grid of K-element blocks, any K>=1.
 */
void dl_tie728_s16_transpose(int16_t *output, const int16_t *input, int N, int M);
void dl_tie728_s16_block_transpose(int16_t *output, const int16_t *input, int N, int M, int K);
}
