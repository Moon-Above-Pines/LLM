// ============================================================================
// CPU REFERENCE FOR THE STUDENT OPTIMIZATION INTERFACES
//
// This file mirrors the student functions in optimization.cu one-for-one.
// Students should read it as the correctness reference and edit only
// optimization.cu for the DCU submission.  It is compiled only by the CPU
// reference target; it is not a second file students need to modify.
// ============================================================================
#include "../cpu_compat.hpp"
#include "kernels.cuh"
#include "optimization.cuh"

#include <algorithm>
#include <cmath>
#include <cblas.h>
#include <limits>
#include <vector>
// The CPU reference uses the CBLAS interface to call the CPU BLAS library.
namespace {

// CBLAS SGEMM operates on float; the reference buffers use bfloat16 storage.
// Convert at the boundary so the GEMM itself is an ordinary CPU BLAS call.
void reference_gemm(
    hipblasOperation_t trans_a, hipblasOperation_t trans_b,
    int m, int n, int k, float alpha,
    const __hip_bfloat16 *a, int lda,
    const __hip_bfloat16 *b, int ldb,
    float beta, __hip_bfloat16 *c, int ldc) {
    const int a_rows = trans_a == HIPBLAS_OP_N ? m : k;
    const int a_cols = trans_a == HIPBLAS_OP_N ? k : m;
    const int b_rows = trans_b == HIPBLAS_OP_N ? k : n;
    const int b_cols = trans_b == HIPBLAS_OP_N ? n : k;
    std::vector<float> a_float(static_cast<size_t>(lda) * a_cols);
    std::vector<float> b_float(static_cast<size_t>(ldb) * b_cols);
    std::vector<float> c_float(static_cast<size_t>(ldc) * n, 0.0f);

    for (int col = 0; col < a_cols; ++col)
        for (int row = 0; row < a_rows; ++row)
            a_float[static_cast<size_t>(row) + static_cast<size_t>(col) * lda] =
                static_cast<float>(a[static_cast<size_t>(row) + static_cast<size_t>(col) * lda]);
    for (int col = 0; col < b_cols; ++col)
        for (int row = 0; row < b_rows; ++row)
            b_float[static_cast<size_t>(row) + static_cast<size_t>(col) * ldb] =
                static_cast<float>(b[static_cast<size_t>(row) + static_cast<size_t>(col) * ldb]);
    if (beta != 0.0f)
        for (int col = 0; col < n; ++col)
            for (int row = 0; row < m; ++row)
                c_float[static_cast<size_t>(row) + static_cast<size_t>(col) * ldc] =
                    static_cast<float>(c[static_cast<size_t>(row) + static_cast<size_t>(col) * ldc]);

    cblas_sgemm(CblasColMajor,
                trans_a == HIPBLAS_OP_N ? CblasNoTrans : CblasTrans,
                trans_b == HIPBLAS_OP_N ? CblasNoTrans : CblasTrans,
                m, n, k, alpha, a_float.data(), lda,
                b_float.data(), ldb, beta, c_float.data(), ldc);

    for (int col = 0; col < n; ++col)
        for (int row = 0; row < m; ++row)
            c[static_cast<size_t>(row) + static_cast<size_t>(col) * ldc] =
                __hip_bfloat16(c_float[static_cast<size_t>(row) + static_cast<size_t>(col) * ldc]);
}

} // namespace

// TASK 0 reference: in-place gate = SiLU(gate) * up.
void student_silu_gate(__hip_bfloat16 *gate, const __hip_bfloat16 *up,
                       int tokens, int hidden_dim) {
    const size_t count = static_cast<size_t>(tokens) * hidden_dim;
    for (size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(gate[i]);
        gate[i] = __hip_bfloat16((x / (1.0f + std::exp(-x))) *
                                static_cast<float>(up[i]));
    }
}

// TASK 1 reference: normalize each token row independently.
void student_rms_norm(const __hip_bfloat16 *input, __hip_bfloat16 *output,
                      const __hip_bfloat16 *weights, int tokens,
                      int embed_dim, float epsilon) {
    for (int token = 0; token < tokens; ++token) {
        const size_t base = static_cast<size_t>(token) * embed_dim;
        float sum = 0.0f;
        for (int j = 0; j < embed_dim; ++j) {
            const float x = static_cast<float>(input[base + j]);
            sum += x * x;
        }
        const float scale = 1.0f / std::sqrt(sum / embed_dim + epsilon);
        for (int j = 0; j < embed_dim; ++j)
            output[base + j] = __hip_bfloat16(
                static_cast<float>(input[base + j]) * scale *
                static_cast<float>(weights[j]));
    }
}

// TASK 2 reference: mask future positions, then apply stable softmax per row.
void student_causal_softmax(__hip_bfloat16 *scores, int tokens, int num_heads) {
    for (int head = 0; head < num_heads; ++head) {
        for (int row = 0; row < tokens; ++row) {
            const size_t base = (static_cast<size_t>(head) * tokens + row) * tokens;
            for (int col = row + 1; col < tokens; ++col)
                scores[base + col] = __hip_bfloat16(-65504.0f);

            float maximum = -std::numeric_limits<float>::infinity();
            for (int col = 0; col < tokens; ++col)
                maximum = std::max(maximum, static_cast<float>(scores[base + col]));
            float sum = 0.0f;
            for (int col = 0; col < tokens; ++col)
                sum += std::exp(static_cast<float>(scores[base + col]) - maximum);
            for (int col = 0; col < tokens; ++col)
                scores[base + col] = __hip_bfloat16(
                    std::exp(static_cast<float>(scores[base + col]) - maximum) / sum);
        }
    }
}

// TASK 3 reference: Q/K/V projection with the same column-major BLAS
// contract used by main.cpp and the DCU starter.
void student_qkv_projection(
    hipblasHandle_t handle,
    const __hip_bfloat16 *wq, const __hip_bfloat16 *wk,
    const __hip_bfloat16 *wv, const __hip_bfloat16 *input,
    __hip_bfloat16 *q, __hip_bfloat16 *k, __hip_bfloat16 *v,
    int tokens, int embed_dim, int kv_dim) {
    (void)handle;
    const float alpha = 1.0f, beta = 0.0f;
    reference_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N,
                   embed_dim, tokens, embed_dim, alpha, wq, embed_dim,
                   input, embed_dim, beta, q, embed_dim);
    reference_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N,
                   kv_dim, tokens, embed_dim, alpha, wk, embed_dim,
                   input, embed_dim, beta, k, kv_dim);
    reference_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N,
                   kv_dim, tokens, embed_dim, alpha, wv, embed_dim,
                   input, embed_dim, beta, v, kv_dim);
}

// TASK 4 reference: one prefill head's K^T Q product.
hipblasStatus_t student_prefill_qk(
    hipblasHandle_t handle, const float *alpha,
    const __hip_bfloat16 *k_head, int k_lda,
    const __hip_bfloat16 *q_head, int q_lda,
    const float *beta, __hip_bfloat16 *scores, int score_ld,
    int prompt_len) {
    (void)handle;
    reference_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N,
                   prompt_len, prompt_len, 64, *alpha,
                   k_head, k_lda, q_head, q_lda,
                   *beta, scores, score_ld);
    return HIPBLAS_STATUS_SUCCESS;
}

// TASK 5 reference: normalized attention scores multiplied by one V head.
hipblasStatus_t student_prefill_av(
    hipblasHandle_t handle, const float *alpha,
    const __hip_bfloat16 *v_head, int v_lda,
    const __hip_bfloat16 *scores, int score_ld,
    const float *beta, __hip_bfloat16 *output, int output_ld,
    int prompt_len) {
    (void)handle;
    reference_gemm(HIPBLAS_OP_N, HIPBLAS_OP_N,
                   64, prompt_len, prompt_len, *alpha,
                   v_head, v_lda, scores, score_ld,
                   *beta, output, output_ld);
    return HIPBLAS_STATUS_SUCCESS;
}

// TASK 6 reference: gate projection, up projection, SiLU gating, down.
void student_mlp_projection(
    hipblasHandle_t handle,
    const __hip_bfloat16 *gate_w, const __hip_bfloat16 *up_w,
    const __hip_bfloat16 *down_w, const __hip_bfloat16 *input,
    __hip_bfloat16 *gate, __hip_bfloat16 *up, __hip_bfloat16 *down,
    int tokens, int embed_dim, int hidden_dim) {
    (void)handle;
    const float alpha = 1.0f, beta = 0.0f;
    reference_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N,
                   hidden_dim, tokens, embed_dim, alpha, gate_w, embed_dim,
                   input, embed_dim, beta, gate, hidden_dim);
    reference_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N,
                   hidden_dim, tokens, embed_dim, alpha, up_w, embed_dim,
                   input, embed_dim, beta, up, hidden_dim);
    student_silu_gate(gate, up, tokens, hidden_dim);
    reference_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N,
                   embed_dim, tokens, hidden_dim, alpha, down_w, hidden_dim,
                   gate, hidden_dim, beta, down, embed_dim);
}

// TASK 7 reference: gather token embeddings for prefill and decode.
void student_embedding_gather(int *token_ids, __hip_bfloat16 *output,
                              __hip_bfloat16 *embedding_table, int tokens) {
    embeddingGather(token_ids, output, embedding_table, tokens);
}

void student_embedding_gather_decode(int *token_ids, int tokens,
                                     __hip_bfloat16 *output,
                                     __hip_bfloat16 *embedding_table) {
    embeddingGatherDecode(token_ids, tokens, output, embedding_table);
}

// TASK 8 reference: rotate prefill rows or one decode position.
void student_rope(__hip_bfloat16 *input, int tokens, int proj_dim) {
    rope(input, tokens, proj_dim);
}

void student_rope_decode(__hip_bfloat16 *input, int position, int proj_dim) {
    ropeDecode(input, position, proj_dim);
}

// TASK 9 reference: residual addition over token embedding rows.
void student_residual_add(__hip_bfloat16 *hidden, __hip_bfloat16 *residual,
                          int tokens) {
    residualAdd(hidden, residual, tokens);
}

// TASK 10 reference: decode attention over the paged KV cache.
void student_paged_attention(int layer, int num_active_slots,
                             __hip_bfloat16 *q_proj,
                             __hip_bfloat16 *kv_cache,
                             int *block_table_gpu, int *gpu_seq_lens,
                             int *gpu_active_slots,
                             __hip_bfloat16 *output) {
    pagedAttention(layer, num_active_slots, q_proj, kv_cache, block_table_gpu,
                   gpu_seq_lens, gpu_active_slots, output);
}
