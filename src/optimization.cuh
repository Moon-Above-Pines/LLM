#pragma once

// Student-facing DCU optimization hooks.
//
// The CPU build provides read-only, one-for-one reference implementations in
// optimization_cpu.cpp. The DCU build provides starter implementations in
// optimization.cu. Students should edit optimization.cu and keep these
// signatures stable; the task numbers match STUDENT_TASKS.md.

#ifdef QDU_CPU
#include "../cpu_compat.hpp"
#else
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>
#endif

// TASK 0: elementwise SwiGLU gate, gate = SiLU(gate) * up.
void student_silu_gate(__hip_bfloat16 *gate, const __hip_bfloat16 *up,
                       int tokens, int hidden_dim);

// TASK 1: RMSNorm over the final dimension of each token row.
void student_rms_norm(const __hip_bfloat16 *input, __hip_bfloat16 *output,
                      const __hip_bfloat16 *weights, int tokens,
                      int embed_dim, float epsilon);

// TASK 2: apply the causal mask and row-wise stable softmax to [heads, T, T].
void student_causal_softmax(__hip_bfloat16 *scores, int tokens, int num_heads);

// TASK 3: Q/K/V projections for one prefill or decode batch.
void student_qkv_projection(
    hipblasHandle_t handle,
    const __hip_bfloat16 *wq,
    const __hip_bfloat16 *wk,
    const __hip_bfloat16 *wv,
    const __hip_bfloat16 *input,
    __hip_bfloat16 *q,
    __hip_bfloat16 *k,
    __hip_bfloat16 *v,
    int tokens,
    int embed_dim,
    int kv_dim);

// TASK 4: prefill QK. Computes scores = alpha * K^T * Q + beta * scores.
// K/Q are laid out exactly as in the existing HIPBLAS calls in main.cpp.
hipblasStatus_t student_prefill_qk(
    hipblasHandle_t handle,
    const float *alpha,
    const __hip_bfloat16 *k_head,
    int k_lda,
    const __hip_bfloat16 *q_head,
    int q_lda,
    const float *beta,
    __hip_bfloat16 *scores,
    int score_ld,
    int prompt_len);

// TASK 5: prefill AV. Computes output = alpha * scores * V + beta * output.
hipblasStatus_t student_prefill_av(
    hipblasHandle_t handle,
    const float *alpha,
    const __hip_bfloat16 *v_head,
    int v_lda,
    const __hip_bfloat16 *scores,
    int score_ld,
    const float *beta,
    __hip_bfloat16 *output,
    int output_ld,
    int prompt_len);

// TASK 6: MLP gate/up projections, SiLU gating, and down projection.
void student_mlp_projection(
    hipblasHandle_t handle,
    const __hip_bfloat16 *gate_w,
    const __hip_bfloat16 *up_w,
    const __hip_bfloat16 *down_w,
    const __hip_bfloat16 *input,
    __hip_bfloat16 *gate,
    __hip_bfloat16 *up,
    __hip_bfloat16 *down,
    int tokens,
    int embed_dim,
    int hidden_dim);

// TASK 7: gather token embeddings for prefill and decode.
void student_embedding_gather(int *token_ids, __hip_bfloat16 *output,
                              __hip_bfloat16 *embedding_table, int tokens); // 本行不要改动
void student_embedding_gather_decode(int *token_ids, int tokens,
                                     __hip_bfloat16 *output,
                                     __hip_bfloat16 *embedding_table); // 本行不要改动

// TASK 8: apply RoPE to prefill rows or one decode position.
void student_rope(__hip_bfloat16 *input, int tokens, int proj_dim); // 本行不要改动
void student_rope_decode(__hip_bfloat16 *input, int position, int proj_dim); // 本行不要改动

// TASK 9: add the residual buffer to hidden state, one embedding row per token.
void student_residual_add(__hip_bfloat16 *hidden, __hip_bfloat16 *residual,
                          int tokens); // 本行不要改动

// TASK 10: decode attention over the paged KV cache.
void student_paged_attention(int layer, int num_active_slots,
                             __hip_bfloat16 *q_proj,
                             __hip_bfloat16 *kv_cache,
                             int *block_table_gpu, int *gpu_seq_lens,
                             int *gpu_active_slots,
                             __hip_bfloat16 *output); // 本行不要改动
