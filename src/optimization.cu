// ============================================================================
// STUDENT FILE: CPU-to-DCU porting tasks
//
// TASK 0-10 start with deliberately slow host-reference implementations that
// copy device buffers to the CPU. Replace them with HIP implementations.
//
// For each TASK, read the matching function in optimization_cpu.cpp, then
// replace the fallback with a HIP kernel or HIPBLAS implementation. Preserve
// the signatures and layouts declared in optimization.cuh.
// ============================================================================
#include "optimization.cuh"
#include "kernels.cuh"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using bf16 = __hip_bfloat16;
constexpr int HEAD_DIM = 64;
constexpr int EMBED_DIM = 2048;
constexpr int KV_DIM = 512;
constexpr int Q_HEADS = 32;
constexpr int GQA_RATIO = 4;
constexpr int PAGE_SIZE = 16;
constexpr int MAX_SEQ_LEN = 8192;
constexpr int MAX_BLOCKS_PER_SEQ = MAX_SEQ_LEN / PAGE_SIZE;
constexpr int MAX_SEQUENCES = 8;
constexpr int NUM_LAYERS = 16;
constexpr int V_OFFSET_BYTES = PAGE_SIZE * KV_DIM * sizeof(bf16);
constexpr int BLOCK_BYTES = 2 * V_OFFSET_BYTES;
inline bf16 bf(float value) { return bf16(value); }

inline void check(hipError_t status, const char *where) {
    if (status != hipSuccess) {
        std::cerr << "optimization fallback: " << where << " failed\n";
        std::abort();
    }
}

// Host-side CBLAS fallback matching the column-major BLAS contract.
void host_gemm(hipblasOperation_t trans_a, hipblasOperation_t trans_b,
               int m, int n, int k, float alpha,
               const bf16 *a_device, int lda,
               const bf16 *b_device, int ldb,
               float beta, bf16 *c_device, int ldc) {
    const int a_cols = trans_a == HIPBLAS_OP_N ? k : m;
    const int b_cols = trans_b == HIPBLAS_OP_N ? n : k;
    const size_t a_count = static_cast<size_t>(lda) * a_cols;
    const size_t b_count = static_cast<size_t>(ldb) * b_cols;
    const size_t c_count = static_cast<size_t>(ldc) * n;
    std::vector<bf16> a_bf(a_count), b_bf(b_count), c_bf;
    std::vector<float> a(a_count), b(b_count), c(c_count, 0.0f);
    check(hipMemcpy(a_bf.data(), a_device, sizeof(bf16) * a_count, hipMemcpyDeviceToHost), "A copy");
    check(hipMemcpy(b_bf.data(), b_device, sizeof(bf16) * b_count, hipMemcpyDeviceToHost), "B copy");
    for (size_t i = 0; i < a_count; ++i) a[i] = static_cast<float>(a_bf[i]);
    for (size_t i = 0; i < b_count; ++i) b[i] = static_cast<float>(b_bf[i]);
    if (beta != 0.0f) {
        c_bf.resize(c_count);
        check(hipMemcpy(c_bf.data(), c_device, sizeof(bf16) * c_count, hipMemcpyDeviceToHost), "C copy");
        for (size_t i = 0; i < c_count; ++i) c[i] = static_cast<float>(c_bf[i]);
    }

    cblas_sgemm(CblasColMajor,
                trans_a == HIPBLAS_OP_N ? CblasNoTrans : CblasTrans,
                trans_b == HIPBLAS_OP_N ? CblasNoTrans : CblasTrans,
                m, n, k, alpha, a.data(), lda, b.data(), ldb,
                beta, c.data(), ldc);

    c_bf.resize(c_count);
    for (size_t i = 0; i < c_count; ++i) c_bf[i] = bf16(c[i]);
    check(hipMemcpy(c_device, c_bf.data(), sizeof(bf16) * c_count, hipMemcpyHostToDevice), "C copy");
}

void host_silu(bf16 *a_device, const bf16 *b_device, int tokens, int hidden_dim) {
    const size_t count = static_cast<size_t>(tokens) * hidden_dim;
    std::vector<bf16> a(count), b(count);
    check(hipMemcpy(a.data(), a_device, sizeof(bf16) * count, hipMemcpyDeviceToHost), "SiLU A copy");
    check(hipMemcpy(b.data(), b_device, sizeof(bf16) * count, hipMemcpyDeviceToHost), "SiLU B copy");
    for (size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(a[i]);
        a[i] = bf16((x / (1.0f + std::exp(-x))) * static_cast<float>(b[i]));
    }
    check(hipMemcpy(a_device, a.data(), sizeof(bf16) * count, hipMemcpyHostToDevice), "SiLU output copy");
}

void host_rms_norm(const bf16 *input_device, bf16 *output_device,
                   const bf16 *weights_device, int tokens, int embed_dim,
                   float epsilon) {
    const size_t count = static_cast<size_t>(tokens) * embed_dim;
    std::vector<bf16> input(count), output(count), weights(embed_dim);
    check(hipMemcpy(input.data(), input_device, sizeof(bf16) * count,
                    hipMemcpyDeviceToHost), "RMS input copy");
    check(hipMemcpy(weights.data(), weights_device, sizeof(bf16) * embed_dim,
                    hipMemcpyDeviceToHost), "RMS weight copy");
    for (int token = 0; token < tokens; ++token) {
        const size_t base = static_cast<size_t>(token) * embed_dim;
        float sum = 0.0f;
        for (int j = 0; j < embed_dim; ++j) {
            const float x = static_cast<float>(input[base + j]);
            sum += x * x;
        }
        const float scale = 1.0f / std::sqrt(sum / embed_dim + epsilon);
        for (int j = 0; j < embed_dim; ++j)
            output[base + j] = bf(static_cast<float>(input[base + j]) * scale *
                                  static_cast<float>(weights[j]));
    }
    check(hipMemcpy(output_device, output.data(), sizeof(bf16) * count,
                    hipMemcpyHostToDevice), "RMS output copy");
}

void host_causal_softmax(bf16 *scores_device, int tokens, int num_heads) {
    const size_t count = static_cast<size_t>(num_heads) * tokens * tokens;
    std::vector<bf16> scores(count);
    check(hipMemcpy(scores.data(), scores_device, sizeof(bf16) * count,
                    hipMemcpyDeviceToHost), "causal softmax input copy");
    for (int head = 0; head < num_heads; ++head) {
        for (int row = 0; row < tokens; ++row) {
            const size_t base = (static_cast<size_t>(head) * tokens + row) * tokens;
            for (int col = row + 1; col < tokens; ++col)
                scores[base + col] = bf(-65504.0f);
            float maximum = -std::numeric_limits<float>::infinity();
            for (int col = 0; col < tokens; ++col)
                maximum = std::max(maximum, static_cast<float>(scores[base + col]));
            float sum = 0.0f;
            for (int col = 0; col < tokens; ++col)
                sum += std::exp(static_cast<float>(scores[base + col]) - maximum);
            for (int col = 0; col < tokens; ++col)
                scores[base + col] = bf(
                    std::exp(static_cast<float>(scores[base + col]) - maximum) / sum);
        }
    }
    check(hipMemcpy(scores_device, scores.data(), sizeof(bf16) * count,
                    hipMemcpyHostToDevice), "causal softmax output copy");
}

void host_embedding_gather(int *ids_device, bf16 *output_device,
                           const bf16 *table_device, int tokens) {
    std::vector<int> ids(tokens);
    std::vector<bf16> table_row(EMBED_DIM), output(static_cast<size_t>(tokens) * EMBED_DIM);
    check(hipMemcpy(ids.data(), ids_device, sizeof(int) * tokens, hipMemcpyDeviceToHost), "embedding ids copy");
    for (int t = 0; t < tokens; ++t) {
        check(hipMemcpy(table_row.data(), table_device + static_cast<size_t>(ids[t]) * EMBED_DIM,
                        sizeof(bf16) * EMBED_DIM, hipMemcpyDeviceToHost), "embedding row copy");
        std::copy(table_row.begin(), table_row.end(), output.begin() + static_cast<size_t>(t) * EMBED_DIM);
    }
    check(hipMemcpy(output_device, output.data(), sizeof(bf16) * output.size(), hipMemcpyHostToDevice), "embedding output copy");
}

void host_rope(bf16 *input_device, int tokens, int position, int proj_dim, bool decode) {
    const size_t count = static_cast<size_t>(decode ? 1 : tokens) * proj_dim;
    std::vector<bf16> input(count);
    check(hipMemcpy(input.data(), input_device, sizeof(bf16) * count, hipMemcpyDeviceToHost), "RoPE input copy");
    const int rows = decode ? 1 : tokens;
    const int heads = proj_dim / HEAD_DIM;
    constexpr float theta = 500000.0f, factor = 32.0f, low_factor = 1.0f, high_factor = 4.0f;
    constexpr int original_max_len = 8192;
    for (int token = 0; token < rows; ++token) {
        const int pos = decode ? position : token;
        for (int h = 0; h < heads; ++h) {
            const size_t base = static_cast<size_t>(token) * proj_dim + h * HEAD_DIM;
            for (int p = 0; p < HEAD_DIM / 2; ++p) {
                float inv_freq = 1.0f / std::pow(theta, 2.0f * p / HEAD_DIM);
                const float wavelength = 2.0f * static_cast<float>(M_PI) / inv_freq;
                const float low = original_max_len / low_factor;
                const float high = original_max_len / high_factor;
                if (wavelength > low) inv_freq /= factor;
                else if (wavelength >= high) {
                    const float smooth = (original_max_len / wavelength - low_factor) / (high_factor - low_factor);
                    inv_freq = (1.0f - smooth) * (inv_freq / factor) + smooth * inv_freq;
                }
                const float angle = pos * inv_freq;
                const float c = std::cos(angle), s = std::sin(angle);
                const float x = static_cast<float>(input[base + p]);
                const float y = static_cast<float>(input[base + p + HEAD_DIM / 2]);
                input[base + p] = bf(x * c - y * s);
                input[base + p + HEAD_DIM / 2] = bf(x * s + y * c);
            }
        }
    }
    check(hipMemcpy(input_device, input.data(), sizeof(bf16) * count, hipMemcpyHostToDevice), "RoPE output copy");
}

void host_residual_add(bf16 *hidden_device, const bf16 *residual_device, int tokens) {
    const size_t count = static_cast<size_t>(tokens) * EMBED_DIM;
    std::vector<bf16> hidden(count), residual(count);
    check(hipMemcpy(hidden.data(), hidden_device, sizeof(bf16) * count, hipMemcpyDeviceToHost), "residual hidden copy");
    check(hipMemcpy(residual.data(), residual_device, sizeof(bf16) * count, hipMemcpyDeviceToHost), "residual input copy");
    for (size_t i = 0; i < count; ++i)
        hidden[i] = bf(static_cast<float>(hidden[i]) + static_cast<float>(residual[i]));
    check(hipMemcpy(hidden_device, hidden.data(), sizeof(bf16) * count, hipMemcpyHostToDevice), "residual output copy");
}

void host_paged_attention(int layer, int active_count, bf16 *query_device,
                          bf16 *cache_device, int *table_device,
                          int *seq_lens_device, int *active_slots_device,
                          bf16 *output_device) {
    std::vector<int> seq_lens(active_count), active_slots(active_count);
    const size_t table_count = static_cast<size_t>(MAX_SEQUENCES) * NUM_LAYERS * MAX_BLOCKS_PER_SEQ;
    std::vector<int> table(table_count);
    std::vector<bf16> query(static_cast<size_t>(active_count) * EMBED_DIM);
    std::vector<bf16> output(query.size());
    check(hipMemcpy(seq_lens.data(), seq_lens_device, sizeof(int) * active_count, hipMemcpyDeviceToHost), "paged seq lens copy");
    check(hipMemcpy(active_slots.data(), active_slots_device, sizeof(int) * active_count, hipMemcpyDeviceToHost), "paged active slots copy");
    check(hipMemcpy(table.data(), table_device, sizeof(int) * table_count, hipMemcpyDeviceToHost), "paged block table copy");
    check(hipMemcpy(query.data(), query_device, sizeof(bf16) * query.size(), hipMemcpyDeviceToHost), "paged query copy");
    std::vector<bf16> k_rows(static_cast<size_t>(seq_lens.empty() ? 0 : *std::max_element(seq_lens.begin(), seq_lens.end())) * KV_DIM);
    std::vector<bf16> v_rows(k_rows.size());
    for (int a = 0; a < active_count; ++a) {
        const int slot = active_slots[a], seq_len = seq_lens[a];
        k_rows.resize(static_cast<size_t>(seq_len) * KV_DIM);
        v_rows.resize(k_rows.size());
        for (int tok = 0; tok < seq_len; ++tok) {
            const int logical = tok / PAGE_SIZE, in_page = tok % PAGE_SIZE;
            const size_t table_index = static_cast<size_t>(slot) * NUM_LAYERS * MAX_BLOCKS_PER_SEQ +
                                       static_cast<size_t>(layer) * MAX_BLOCKS_PER_SEQ + logical;
            const int physical = table[table_index];
            const size_t k_offset = static_cast<size_t>(physical) * BLOCK_BYTES +
                                    static_cast<size_t>(in_page) * KV_DIM * sizeof(bf16);
            const size_t v_offset = static_cast<size_t>(physical) * BLOCK_BYTES + V_OFFSET_BYTES +
                                    static_cast<size_t>(in_page) * KV_DIM * sizeof(bf16);
            check(hipMemcpy(k_rows.data() + static_cast<size_t>(tok) * KV_DIM,
                            reinterpret_cast<char *>(cache_device) + k_offset,
                            sizeof(bf16) * KV_DIM, hipMemcpyDeviceToHost), "paged K copy");
            check(hipMemcpy(v_rows.data() + static_cast<size_t>(tok) * KV_DIM,
                            reinterpret_cast<char *>(cache_device) + v_offset,
                            sizeof(bf16) * KV_DIM, hipMemcpyDeviceToHost), "paged V copy");
        }
        for (int qh = 0; qh < Q_HEADS; ++qh) {
            const int kh = qh / GQA_RATIO;
            float maximum = -std::numeric_limits<float>::infinity(), denominator = 0.0f;
            float accum[HEAD_DIM] = {};
            for (int tok = 0; tok < seq_len; ++tok) {
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; ++d)
                    dot += static_cast<float>(query[static_cast<size_t>(a) * EMBED_DIM + qh * HEAD_DIM + d]) *
                           static_cast<float>(k_rows[static_cast<size_t>(tok) * KV_DIM + kh * HEAD_DIM + d]);
                const float score = dot / 8.0f, new_maximum = std::max(maximum, score);
                const float old_scale = std::isfinite(maximum) ? std::exp(maximum - new_maximum) : 0.0f;
                const float e = std::exp(score - new_maximum);
                denominator = denominator * old_scale + e;
                for (int d = 0; d < HEAD_DIM; ++d)
                    accum[d] = accum[d] * old_scale + e * static_cast<float>(v_rows[static_cast<size_t>(tok) * KV_DIM + kh * HEAD_DIM + d]);
                maximum = new_maximum;
            }
            for (int d = 0; d < HEAD_DIM; ++d)
                output[static_cast<size_t>(a) * EMBED_DIM + qh * HEAD_DIM + d] = bf(denominator ? accum[d] / denominator : 0.0f);
        }
    }
    check(hipMemcpy(output_device, output.data(), sizeof(bf16) * output.size(), hipMemcpyHostToDevice), "paged output copy");
}
} // namespace

// TASK 0: port the elementwise SiLU gate to a DCU kernel.
void student_silu_gate(bf16 *gate, const bf16 *up, int tokens, int hidden_dim) { // 本行不要改动
    host_silu(gate, up, tokens, hidden_dim);
}

// TASK 1: port RMSNorm and its per-token reduction to a DCU kernel.
void student_rms_norm(const bf16 *input, bf16 *output, const bf16 *weights,
                      int tokens, int embed_dim, float epsilon) { // 本行不要改动
    host_rms_norm(input, output, weights, tokens, embed_dim, epsilon);
}

// TASK 2: port causal masking and row-wise softmax, ideally as one fused kernel.
void student_causal_softmax(bf16 *scores, int tokens, int num_heads) { // 本行不要改动
    host_causal_softmax(scores, tokens, num_heads);
}

// TASK 3: port the three CPU linear projections for Q, K, and V.
void student_qkv_projection(
    hipblasHandle_t handle, const bf16 *wq, const bf16 *wk, const bf16 *wv,
    const bf16 *input, bf16 *q, bf16 *k, bf16 *v,
    int tokens, int embed_dim, int kv_dim) { // 本行不要改动
    (void)handle;
    host_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, embed_dim, tokens, embed_dim,
              1.0f, wq, embed_dim, input, embed_dim, 0.0f, q, embed_dim);
    host_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, kv_dim, tokens, embed_dim,
              1.0f, wk, embed_dim, input, embed_dim, 0.0f, k, kv_dim);
    host_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, kv_dim, tokens, embed_dim,
              1.0f, wv, embed_dim, input, embed_dim, 0.0f, v, kv_dim);
}

// TASK 4: port one attention head's scaled K^T Q product.
hipblasStatus_t student_prefill_qk(
    hipblasHandle_t handle, const float *alpha,
    const bf16 *k_head, int k_lda, const bf16 *q_head, int q_lda,
    const float *beta, bf16 *scores, int score_ld, int prompt_len) { // 本行不要改动
    (void)handle;
    host_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, prompt_len, prompt_len, HEAD_DIM,
              *alpha, k_head, k_lda, q_head, q_lda, *beta, scores, score_ld);
    return HIPBLAS_STATUS_SUCCESS;
}

// TASK 5: port one attention head's normalized-score times V product.
hipblasStatus_t student_prefill_av(
    hipblasHandle_t handle, const float *alpha,
    const bf16 *v_head, int v_lda, const bf16 *scores, int score_ld,
    const float *beta, bf16 *output, int output_ld, int prompt_len) { // 本行不要改动
    (void)handle;
    host_gemm(HIPBLAS_OP_N, HIPBLAS_OP_N, HEAD_DIM, prompt_len, prompt_len,
              *alpha, v_head, v_lda, scores, score_ld, *beta, output, output_ld);
    return HIPBLAS_STATUS_SUCCESS;
}

// TASK 6: port the gate/up projections, SiLU gate, and down projection.
void student_mlp_projection(
    hipblasHandle_t handle, const bf16 *gate_w, const bf16 *up_w,
    const bf16 *down_w, const bf16 *input, bf16 *gate, bf16 *up, bf16 *down,
    int tokens, int embed_dim, int hidden_dim) { // 本行不要改动
    (void)handle;
    host_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, hidden_dim, tokens, embed_dim,
              1.0f, gate_w, embed_dim, input, embed_dim, 0.0f, gate, hidden_dim);
    host_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, hidden_dim, tokens, embed_dim,
              1.0f, up_w, embed_dim, input, embed_dim, 0.0f, up, hidden_dim);
    student_silu_gate(gate, up, tokens, hidden_dim);
    host_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, embed_dim, tokens, hidden_dim,
              1.0f, down_w, hidden_dim, gate, hidden_dim, 0.0f, down, embed_dim);
}

// TASK 7: existing DCU embedding gather implementation.
void student_embedding_gather(int *token_ids, bf16 *output,
                              bf16 *embedding_table, int tokens) { // 本行不要改动
    host_embedding_gather(token_ids, output, embedding_table, tokens);
}

void student_embedding_gather_decode(int *token_ids, int tokens,
                                     bf16 *output, bf16 *embedding_table) { // 本行不要改动
    host_embedding_gather(token_ids, output, embedding_table, tokens);
}

// TASK 8: existing DCU RoPE implementations.
void student_rope(bf16 *input, int tokens, int proj_dim) { // 本行不要改动
    host_rope(input, tokens, 0, proj_dim, false);
}

void student_rope_decode(bf16 *input, int position, int proj_dim) { // 本行不要改动
    host_rope(input, 1, position, proj_dim, true);
}

// TASK 9: existing DCU residual-add implementation.
void student_residual_add(bf16 *hidden, bf16 *residual, int tokens) { // 本行不要改动
    host_residual_add(hidden, residual, tokens);
}

// TASK 10: existing DCU paged-attention implementation.
void student_paged_attention(int layer, int num_active_slots, bf16 *q_proj,
                             bf16 *kv_cache, int *block_table_gpu,
                             int *gpu_seq_lens, int *gpu_active_slots,
                             bf16 *output) { // 本行不要改动
    host_paged_attention(layer, num_active_slots, q_proj, kv_cache, block_table_gpu,
                         gpu_seq_lens, gpu_active_slots, output);
}
