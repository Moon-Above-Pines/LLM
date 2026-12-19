#include "../cpu_compat.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>
#include <cblas.h>

namespace {
constexpr int LAYERS = 16, EMBED = 2048, KV = 512, HEAD = 64;
constexpr int Q_HEADS = 32, GQA = 4, MAX_SEQ = 8192, PAGE = 16;
constexpr int V_OFFSET = PAGE * KV * sizeof(__hip_bfloat16);
constexpr int BLOCK_BYTES = 2 * V_OFFSET;
constexpr int MAX_BLOCKS = MAX_SEQ / PAGE;
float *cos_table = nullptr, *sin_table = nullptr;
inline float f(__hip_bfloat16 x) { return static_cast<float>(x); }
inline __hip_bfloat16 bf(float x) { return __hip_bfloat16(x); }
}

hipblasStatus_t hipblasCreate(hipblasHandle_t *handle) { *handle = nullptr; return HIPBLAS_STATUS_SUCCESS; }
hipblasStatus_t hipblasDestroy(hipblasHandle_t) { return HIPBLAS_STATUS_SUCCESS; }

// CPU implementation of the column-major BLAS contract used by main.cpp.
hipblasStatus_t hipblasGemmEx(hipblasHandle_t,
    hipblasOperation_t trans_a, hipblasOperation_t trans_b,
    int m, int n, int k, const float *alpha,
    const void *a, hipblasDatatype_t, int lda,
    const void *b, hipblasDatatype_t, int ldb,
    const float *beta, void *c, hipblasDatatype_t, int ldc,
    hipblasDatatype_t, hipblasGemmAlgo_t) {
    if (m <= 0 || n <= 0 || k <= 0)
        return 1;
    const auto *aa = static_cast<const __hip_bfloat16 *>(a);
    const auto *bb = static_cast<const __hip_bfloat16 *>(b);
    auto *cc = static_cast<__hip_bfloat16 *>(c);
    float b_scale = beta ? *beta : 0.0f;
    const int a_rows = trans_a == HIPBLAS_OP_N ? m : k;
    const int a_cols = trans_a == HIPBLAS_OP_N ? k : m;
    const int b_rows = trans_b == HIPBLAS_OP_N ? k : n;
    const int b_cols = trans_b == HIPBLAS_OP_N ? n : k;
    const int a_ld = trans_a == HIPBLAS_OP_N ? lda : lda;
    const int b_ld = trans_b == HIPBLAS_OP_N ? ldb : ldb;
    std::vector<float> af((size_t)a_ld * a_cols), bf32((size_t)b_ld * b_cols);
    std::vector<float> cf((size_t)ldc * n);
    for (int col = 0; col < a_cols; ++col)
        for (int row = 0; row < a_rows; ++row)
            af[(size_t)row + (size_t)col * a_ld] = f(aa[(size_t)row + (size_t)col * lda]);
    for (int col = 0; col < b_cols; ++col)
        for (int row = 0; row < b_rows; ++row)
            bf32[(size_t)row + (size_t)col * b_ld] = f(bb[(size_t)row + (size_t)col * ldb]);
    if (b_scale != 0.0f)
        for (int col = 0; col < n; ++col)
            for (int row = 0; row < m; ++row)
                cf[(size_t)row + (size_t)col * ldc] = f(cc[(size_t)row + (size_t)col * ldc]);
    cblas_sgemm(CblasColMajor,
        trans_a == HIPBLAS_OP_N ? CblasNoTrans : CblasTrans,
        trans_b == HIPBLAS_OP_N ? CblasNoTrans : CblasTrans,
        m, n, k, alpha ? *alpha : 1.0f, af.data(), lda,
        bf32.data(), ldb, beta ? *beta : 0.0f, cf.data(), ldc);
    for (int col = 0; col < n; ++col)
        for (int row = 0; row < m; ++row)
            cc[(size_t)row + (size_t)col * ldc] = bf(cf[(size_t)row + (size_t)col * ldc]);
    return HIPBLAS_STATUS_SUCCESS;
}

void init_rope_frequencies(int head_dim, int max_seq_len, float theta,
                           float factor, float low_factor, float high_factor,
                           int original_max_len) {
    free_rope_frequencies();
    const int half = head_dim / 2;
    std::vector<float> inv(half);
    for (int i = 0; i < half; ++i) {
        float base = 1.0f / std::pow(theta, 2.0f * i / head_dim);
        float wavelength = 2.0f * static_cast<float>(M_PI) / base;
        float low = original_max_len / low_factor, high = original_max_len / high_factor;
        if (wavelength > low) base /= factor;
        else if (wavelength >= high) {
            float smooth = (original_max_len / wavelength - low_factor) / (high_factor - low_factor);
            base = (1.0f - smooth) * (base / factor) + smooth * base;
        }
        inv[i] = base;
    }
    cos_table = new float[(size_t)max_seq_len * head_dim];
    sin_table = new float[(size_t)max_seq_len * head_dim];
    for (int pos = 0; pos < max_seq_len; ++pos)
        for (int i = 0; i < half; ++i) {
            float angle = pos * inv[i], c = std::cos(angle), s = std::sin(angle);
            cos_table[(size_t)pos * head_dim + 2 * i] = cos_table[(size_t)pos * head_dim + 2 * i + 1] = c;
            sin_table[(size_t)pos * head_dim + 2 * i] = sin_table[(size_t)pos * head_dim + 2 * i + 1] = s;
        }
}
void free_rope_frequencies() { delete[] cos_table; delete[] sin_table; cos_table = sin_table = nullptr; }

void embeddingGather(int *tokens, __hip_bfloat16 *out, __hip_bfloat16 *table, int count) {
    for (int t = 0; t < count; ++t)
        std::memcpy(out + (size_t)t * EMBED, table + (size_t)tokens[t] * EMBED, EMBED * sizeof(*out));
}
void embeddingGatherDecode(int *tokens, int count, __hip_bfloat16 *out, __hip_bfloat16 *table) {
    embeddingGather(tokens, out, table, count);
}
void rmsNorm(__hip_bfloat16 *in, __hip_bfloat16 *out, __hip_bfloat16 *weights, int count) {
    for (int t = 0; t < count; ++t) {
        float sum = 0;
        for (int j = 0; j < EMBED; ++j) { float x = f(in[(size_t)t * EMBED + j]); sum += x * x; }
        float scale = 1.0f / std::sqrt(sum / EMBED + 1e-5f);
        for (int j = 0; j < EMBED; ++j)
            out[(size_t)t * EMBED + j] = bf(f(in[(size_t)t * EMBED + j]) * scale * f(weights[j]));
    }
}
void rope(__hip_bfloat16 *in, int tokens, int proj_dim) {
    int heads = proj_dim / HEAD, half = HEAD / 2;
    for (int t = 0; t < tokens; ++t) for (int h = 0; h < heads; ++h) for (int p = 0; p < half; ++p) {
        size_t base = (size_t)t * proj_dim + h * HEAD;
        float x = f(in[base + p]), y = f(in[base + p + half]);
        size_t ti = (size_t)t * HEAD + 2 * p;
        in[base + p] = bf(x * cos_table[ti] - y * sin_table[ti]);
        in[base + p + half] = bf(x * sin_table[ti] + y * cos_table[ti]);
    }
}
void ropeDecode(__hip_bfloat16 *in, int pos, int proj_dim) {
    int heads = proj_dim / HEAD, half = HEAD / 2;
    for (int h = 0; h < heads; ++h) for (int p = 0; p < half; ++p) {
        size_t base = h * HEAD; float x = f(in[base + p]), y = f(in[base + p + half]);
        size_t ti = (size_t)pos * HEAD + 2 * p;
        in[base + p] = bf(x * cos_table[ti] - y * sin_table[ti]);
        in[base + p + half] = bf(x * sin_table[ti] + y * cos_table[ti]);
    }
}
void causalMask(__hip_bfloat16 *scores, int tokens) {
    for (int h = 0; h < Q_HEADS; ++h) for (int r = 0; r < tokens; ++r)
        for (int c = r + 1; c < tokens; ++c)
            scores[((size_t)h * tokens + r) * tokens + c] = bf(-65504.0f);
}
void softmax(__hip_bfloat16 *scores, int tokens) {
    for (int h = 0; h < Q_HEADS; ++h) for (int r = 0; r < tokens; ++r) {
        auto *row = scores + ((size_t)h * tokens + r) * tokens;
        float mx = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < tokens; ++c) mx = std::max(mx, f(row[c]));
        float denom = 0; for (int c = 0; c < tokens; ++c) denom += std::exp(f(row[c]) - mx);
        for (int c = 0; c < tokens; ++c) row[c] = bf(std::exp(f(row[c]) - mx) / denom);
    }
}
void softmaxDecode(__hip_bfloat16 *, int) {}
void residualAdd(__hip_bfloat16 *x, __hip_bfloat16 *res, int count) {
    size_t n = (size_t)count * EMBED;
    for (size_t i = 0; i < n; ++i) x[i] = bf(f(x[i]) + f(res[i]));
}
void silu(__hip_bfloat16 *a, __hip_bfloat16 *b, int count) {
    size_t n = (size_t)count * 8192;
    for (size_t i = 0; i < n; ++i) { float x = f(a[i]); a[i] = bf(x / (1.0f + std::exp(-x)) * f(b[i])); }
}

void pagedAttention(int layer, int active_count, __hip_bfloat16 *q,
                    __hip_bfloat16 *cache, int *table, int *seq_lens,
                    int *active_slots, __hip_bfloat16 *output) {
    for (int a = 0; a < active_count; ++a) {
        int slot = active_slots[a], seq_len = seq_lens[a];
        int blocks = (seq_len + PAGE - 1) / PAGE;
        for (int qh = 0; qh < Q_HEADS; ++qh) {
            int kh = qh / GQA; float mx = -std::numeric_limits<float>::infinity(), denom = 0;
            float accum[HEAD] = {};
            for (int tok = 0; tok < seq_len; ++tok) {
                int logical = tok / PAGE, in_page = tok % PAGE;
                if (logical >= blocks) break;
                int physical = table[slot * LAYERS * MAX_BLOCKS + layer * MAX_BLOCKS + logical];
                size_t page = (size_t)physical * BLOCK_BYTES;
                auto *k = reinterpret_cast<__hip_bfloat16 *>(reinterpret_cast<char *>(cache) + page + ((size_t)in_page * KV + kh * HEAD) * sizeof(__hip_bfloat16));
                auto *v = reinterpret_cast<__hip_bfloat16 *>(reinterpret_cast<char *>(cache) + page + V_OFFSET + ((size_t)in_page * KV + kh * HEAD) * sizeof(__hip_bfloat16));
                float dot = 0;
                for (int d = 0; d < HEAD; ++d) dot += f(q[(size_t)a * EMBED + qh * HEAD + d]) * f(k[d]);
                float score = dot / 8.0f, new_mx = std::max(mx, score);
                float old_scale = std::isfinite(mx) ? std::exp(mx - new_mx) : 0.0f;
                float e = std::exp(score - new_mx);
                denom = denom * old_scale + e;
                for (int d = 0; d < HEAD; ++d) accum[d] = accum[d] * old_scale + e * f(v[d]);
                mx = new_mx;
            }
            for (int d = 0; d < HEAD; ++d)
                output[(size_t)a * EMBED + qh * HEAD + d] = bf(denom ? accum[d] / denom : 0.0f);
        }
    }
}
