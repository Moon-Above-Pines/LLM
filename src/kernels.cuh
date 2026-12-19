#pragma once

#ifdef QDU_CPU
#include "../cpu_compat.hpp"
#else
#include <hip/hip_bf16.h>
#endif

// prefill
void embeddingGather(int *gpu_input_tokens, __hip_bfloat16 *gpu_input_embeds, __hip_bfloat16 *embed_tokens, int num_input_tokens);
void rmsNorm(__hip_bfloat16 *input, __hip_bfloat16 *output, __hip_bfloat16 *norm_weights, int num_tokens);
void init_rope_frequencies(int head_dim, int max_seq_len, float rope_theta,float factor, float low_freq_factor,float high_freq_factor, int original_max_len);
void free_rope_frequencies(void);
void rope(__hip_bfloat16 *input, int num_tokens, int proj_dim);
void causalMask(__hip_bfloat16 *input, int num_tokens);
void softmax(__hip_bfloat16 *input, int num_tokens);
void residualAdd(__hip_bfloat16 *input, __hip_bfloat16 *input_embeds, int num_tokens);
void silu(__hip_bfloat16 *a, __hip_bfloat16 *b, int num_tokens);

// decode
void embeddingGatherDecode(int *gpu_last_tokens, int num_tokens, __hip_bfloat16 *output, __hip_bfloat16 *embed_tokens);
void ropeDecode(__hip_bfloat16 *input, int position_in_sequence, int proj_dim);
void softmaxDecode(__hip_bfloat16 *input, int seq_len);

// TASK 4 (advanced): decode attention over paged KV cache.  The starter GPU
// implementation lives in kernels.cu.  FlashAttention-style tiling is an
// optional optimization; the block-table layout must remain compatible.
void pagedAttention(int layer, int num_active_slots, __hip_bfloat16 *q_proj, __hip_bfloat16 *kv_cache, int *block_table_gpu, int *gpu_seq_lens, int *gpu_active_slots, __hip_bfloat16 *output);
