#include <iostream>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <vector>

// 性能指标结构体
struct PerfMetrics {
    double ttft_ms = 0;
    double tpot_ms = 0;
    double throughput = 0;
    int prompt_tokens = 0;
    int output_tokens = 0;
    double score() const { return 0.0; } // unused - see final composite score
};

using Clock = std::chrono::high_resolution_clock;

static double median_ms(std::vector<double> samples) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    const size_t middle = samples.size() / 2;
    if (samples.size() % 2 == 1) return samples[middle];
    return 0.5 * (samples[middle - 1] + samples[middle]);
}

#include <numeric>
#include <map>
#include <fstream>
#ifdef QDU_CPU
#include "../cpu_compat.hpp"
#else
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>
#endif
#include <queue>
#define JSON_USE_IMPLICIT_CONVERSIONS 0
#include "json.hpp"
#include "kernels.cuh"
#include "optimization.cuh"

#if defined(USE_HIP) || defined(QDU_CPU)
int run_optimization_correctness();
#endif

using json = nlohmann::json;

constexpr int MAX_NEW_TOKENS_GENERATED = 100; // 100 tokens for stable TPOT
constexpr int B_TO_MB = 1024 * 1024;
constexpr int B_TO_GB = 1024 * 1024 * 1024;
constexpr int N_LAYERS = 16; // TODO: hardcoded for llama 3.2 1B, just like any other value for now
constexpr int EMBEDDING_LENGTH = 2048;
constexpr int HIDDEN_DIM = 8192;
constexpr int KV_DIM = 512;
constexpr int HEAD_DIM = 64;
constexpr int NUM_Q_HEADS = 32;
constexpr int NUM_K_HEADS = 8;
constexpr int NUM_V_HEADS = 8;
constexpr int GQA_Q_TO_K_RATIO = 4;
constexpr int GQA_ATTN_SCORES_TO_V_RATIO = 4;
constexpr int VOCAB_SIZE = 128256;
constexpr int END_OF_TEXT_TOKEN_ID = 128001; // <|end_of_text|>
constexpr int EOT_ID_TOKEN_ID = 128009;      // <|eot_id|>
constexpr int MAX_SEQ_LEN = 8192;            // extended for 7800-token prompt
constexpr int MAX_BATCH_SIZE = 8;            // compile-time upper bound
constexpr int MAX_PROMPT_LEN = 8192;          // supports up to 7800-token prompts
constexpr int MAX_BUFFER_SIZE = std::max(MAX_PROMPT_LEN, MAX_BATCH_SIZE);
constexpr int BLOCK_SIZE = 16; // TODO: tunable as well, defined the size of a single page in pagedattn
constexpr int V_OFFSET = BLOCK_SIZE * KV_DIM * sizeof(__hip_bfloat16);
constexpr int BLOCK_BYTES = V_OFFSET * 2;                         // * 2 because K and V
constexpr size_t KV_CACHE_SIZE_BYTES = 8ULL * 1024 * 1024 * 1024; // 8GB for 8192 seq len
constexpr int MAX_BLOCKS_PER_SEQ = MAX_SEQ_LEN / BLOCK_SIZE;      // 2048 / 16 = 128
constexpr int NUM_BLOCKS = KV_CACHE_SIZE_BYTES / BLOCK_BYTES;     // 2*1024*1024*1024/(16*512*2*2) = 65536
constexpr int MAX_SEQUENCES = MAX_BATCH_SIZE;

// 检查 GPU 设备信息（显存大小、SM 数量等），初始化时调用一次
int checkGPUStatus()
{
#ifdef QDU_CPU
    std::cout << "Device: CPU reference backend\n";
    return 0;
#else
    int device_count = 0;
    hipGetDeviceCount(&device_count);
    if (device_count == 0)
    {
        std::cerr << "No CUDA devices found\n";
        return 1;
    }

    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << "\n";
    std::cout << "Compute capability: " << prop.major << "." << prop.minor << "\n";
    std::cout << "Global memory: " << prop.totalGlobalMem / B_TO_MB << " MB\n";
    std::cout << "SM count: " << prop.multiProcessorCount << "\n";
    std::cout << "Max threads per block: " << prop.maxThreadsPerBlock << std::endl;
    size_t free_mem;
    size_t total_mem;
    hipMemGetInfo(&free_mem, &total_mem);
    std::cout << "Free memory: " << free_mem / B_TO_GB << "GB, total memory: " << total_mem / B_TO_GB << "GB\n";
    return 0;
#endif
}

struct Weights
{
    __hip_bfloat16 *embed_tokens;
    __hip_bfloat16 *input_layernorm[N_LAYERS];
    __hip_bfloat16 *mlp_gate_proj[N_LAYERS];
    __hip_bfloat16 *mlp_up_proj[N_LAYERS];
    __hip_bfloat16 *mlp_down_proj[N_LAYERS];
    __hip_bfloat16 *post_attn_layernorms[N_LAYERS];
    __hip_bfloat16 *w_k[N_LAYERS];
    __hip_bfloat16 *w_o[N_LAYERS];
    __hip_bfloat16 *w_q[N_LAYERS];
    __hip_bfloat16 *w_v[N_LAYERS];
    __hip_bfloat16 *norm;
};

// 从 model.safetensors 文件读取模型权重并上传到 GPU 显存
int loadWeights(Weights &weights)
{
    if (checkGPUStatus() != 0)
    {
        return 1;
    }

    // READ SAFETENSORS
    std::ifstream safetensors_file("model.safetensors", std::ios_base::binary); // TODO: use args to provide the path or smth
    if (!safetensors_file.is_open())
    {
        std::cout << "Can't open model.safetensors file\n";
        safetensors_file.close();
        return 1;
    }

    // READ SAFETENSORS HEADER SIZE
    uint64_t header_size;
    safetensors_file.read(reinterpret_cast<char *>(&header_size), 8);
    // READ SAFETENSORS HEADER
    std::string header;
    header.resize(header_size);
    safetensors_file.read(header.data(), header_size);
    // READ OFFSETS OF EVERY LAYER (TENSOR) TO KNOW WHERE EVERY LAYER STARTS AND ENDS IN THE MEMORY
    std::unordered_map<std::string, uint64_t> offsets;
    json header_json = json::parse(header);
    uint64_t max_offset = 0;
    for (auto &[key, value] : header_json.items())
    {
        if (key == "__metadata__")
        {
            continue;
        }
        uint64_t offset_end = value["data_offsets"].at(1).get<uint64_t>();
        if (offset_end > max_offset)
        {
            max_offset = offset_end;
        }
        offsets[key] = value["data_offsets"].at(0).get<uint64_t>();
    }

    void *model_weights;
    hipMalloc(&model_weights, max_offset); // max_offset tells where the model weights end in the memory

    std::vector<char> model_weights_cpu;
    model_weights_cpu.resize(max_offset);
    safetensors_file.read(model_weights_cpu.data(), max_offset);

    hipMemcpy(model_weights, model_weights_cpu.data(), max_offset, hipMemcpyHostToDevice);
    safetensors_file.close();
    // BASICALLY A HELPER STRUCT TO HAVE AN EASY ACCESS TO ANY MODEL WEIGHTS ON GPU
    // TODO: right now I know the model structure since it's always llama 3.2 1B-Instruct, but maybe it would be convenient
    //       to store dimensions somewhere for even easier access?
    weights.embed_tokens = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.embed_tokens.weight"));
    weights.norm = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.norm.weight"));
    for (int i = 0; i < N_LAYERS; ++i)
    {
        weights.input_layernorm[i] = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".input_layernorm.weight"));
        weights.mlp_down_proj[i] = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".mlp.down_proj.weight"));
        weights.mlp_gate_proj[i] = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".mlp.gate_proj.weight"));
        weights.mlp_up_proj[i] = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".mlp.up_proj.weight"));
        weights.post_attn_layernorms[i] = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".post_attention_layernorm.weight"));
        weights.w_k[i] = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.k_proj.weight"));
        weights.w_o[i] = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.o_proj.weight"));
        weights.w_q[i] = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.q_proj.weight"));
        weights.w_v[i] = (__hip_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.v_proj.weight"));
    }
    return 0;
}

// TODO: clean up this mess lol XD (I mean, the arguments list is so long, but maybe that's unavoidable, I don't know yet)
// Prefill 阶段：处理一条 prompt 的全序列 attention，计算并缓存 KV，返回第一个输出 token
void prefill(std::vector<int> &prompt, std::queue<std::vector<int>> &queue, int &prompt_len, std::vector<bool> &is_slot_free, int slot, int *gpu_input_tokens, __hip_bfloat16 *input_embeddings, Weights &weights, __hip_bfloat16 *hidden_state, __hip_bfloat16 *rms_norms, __hip_bfloat16 *&q_proj, __hip_bfloat16 *buf_2048_1, hipblasHandle_t cublas_handle, float &q_proj_alpha, float &q_proj_beta, float &k_proj_alpha, float &k_proj_beta, float &v_proj_alpha, float &v_proj_beta, __hip_bfloat16 *prefill_attn_scores, float &attn_alpha, float &attn_beta, __hip_bfloat16 *&attn_scores_v, float &attn_scores_v_alpha, float &attn_scores_v_beta, __hip_bfloat16 *&o_proj, __hip_bfloat16 *buf_2048_2, float &o_proj_alpha, float &o_proj_beta, float &gate_alpha, float &gate_beta, __hip_bfloat16 *gate, float &up_alpha, float &up_beta, __hip_bfloat16 *up, __hip_bfloat16 *&down, float &down_alpha, float &down_beta, float &embed_alpha, float &embed_beta, __hip_bfloat16 *embed_proj, std::vector<__hip_bfloat16> &embed_proj_cpu, std::vector<std::vector<int>> &generated_tokens, std::vector<int> &last_generated_tokens, std::vector<int> &current_prompt_len, __hip_bfloat16 *k_proj_temp_buf, __hip_bfloat16 *v_proj_temp_buf, std::vector<int> &block_table, int *block_table_gpu, std::vector<int> &free_blocks, __hip_bfloat16 *kv_cache)
{
#ifdef QDU_CPU
    (void)q_proj_alpha;
    (void)q_proj_beta;
    (void)k_proj_alpha;
    (void)k_proj_beta;
    (void)v_proj_alpha;
    (void)v_proj_beta;
    (void)gate_alpha;
    (void)gate_beta;
    (void)up_alpha;
    (void)up_beta;
    (void)down_alpha;
    (void)down_beta;
#endif
    prompt = queue.front();
    prompt_len = prompt.size();
    queue.pop();
    is_slot_free[slot] = false;

    hipMemcpy(gpu_input_tokens, prompt.data(), prompt_len * sizeof(int), hipMemcpyHostToDevice);
    student_embedding_gather(gpu_input_tokens, input_embeddings, weights.embed_tokens, prompt_len);

    hipMemcpy(hidden_state,
               input_embeddings,
               prompt_len * EMBEDDING_LENGTH * sizeof(__hip_bfloat16),
               hipMemcpyDeviceToDevice);
    for (int layer = 0; layer < N_LAYERS; ++layer)
    {
        student_rms_norm(hidden_state, rms_norms, weights.input_layernorm[layer],
                         prompt_len, EMBEDDING_LENGTH, 1.0e-5f);

        // STUDENT TASK 0: Q/K/V projections.  The starter uses HIPBLAS.
        // Q = inputs * wq^T; my matrices are row-major, cublas expects column-major
        // it perceives my matrices as transposed
        // there's a trick where C = A * B == C^T = B^T * A^T
        // so in my scenario cublas sees now: Q = inputs^T * wq^T^T = inputs ^T * wq
        // so I need to do: Q^T = wq ^T * inputs
        // the beauty is that we don't need to transpose Q^T back to Q
        // because cublas sees the output as column-major
        // so it's in fact transposed
        // final dim (num_tok, EMBEDDING_LENGTH)
        q_proj = buf_2048_1;
        student_qkv_projection(cublas_handle,
                                weights.w_q[layer], weights.w_k[layer],
                                weights.w_v[layer], rms_norms,
                                q_proj, k_proj_temp_buf, v_proj_temp_buf,
                                prompt_len, EMBEDDING_LENGTH, KV_DIM);
        

        // RoPE now

        student_rope(q_proj, prompt_len, EMBEDDING_LENGTH);
        student_rope(k_proj_temp_buf, prompt_len, KV_DIM);

        // PagedAttention - scatter K and V into blocks
        // slot - index within batch
        // layer - index of layer
        // ceil(prompt_len/BLOCK_SIZE) = number of blocks needed to allocate in block table
        for (int token_idx = 0; token_idx < prompt_len; token_idx += BLOCK_SIZE)
        {
            int num_tokens_to_copy = prompt_len - token_idx;
            if (num_tokens_to_copy > BLOCK_SIZE)
            {
                num_tokens_to_copy = BLOCK_SIZE;
            }
            // read index of physical block from logical block_table
            // if -1, then need to allocate the new block
            // pop from free_blocks
            // write its value to block_table on the same position we read from
            // compute address of this block table in kv_cache
            // write tokens to it
            int block_idx = token_idx / BLOCK_SIZE;
            int block = block_table[slot * N_LAYERS * MAX_BLOCKS_PER_SEQ + layer * MAX_BLOCKS_PER_SEQ + block_idx];
            if (block == -1)
            {
                int physical_block_idx = free_blocks.back();
                free_blocks.pop_back();
                block = physical_block_idx;
                block_table[slot * N_LAYERS * MAX_BLOCKS_PER_SEQ + layer * MAX_BLOCKS_PER_SEQ + block_idx] = block;
            }
            else
            {
                assert(false && "block must be -1 during prefill - what happened?");
                // probably in prefill this doesn't make a lot of sense? but will matter in decode
            }

            // store K
            __hip_bfloat16 *k_cache_ptr = (__hip_bfloat16 *)((char *)kv_cache + (size_t)block * BLOCK_BYTES);
            __hip_bfloat16 *k_proj_ptr = k_proj_temp_buf + token_idx * KV_DIM;
            hipMemcpy(k_cache_ptr, k_proj_ptr, num_tokens_to_copy * KV_DIM * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice);

            // store V
            __hip_bfloat16 *v_cache_ptr = (__hip_bfloat16 *)((char *)kv_cache + (size_t)block * BLOCK_BYTES + V_OFFSET);
            __hip_bfloat16 *v_proj_ptr = v_proj_temp_buf + token_idx * KV_DIM;
            hipMemcpy(v_cache_ptr, v_proj_ptr, num_tokens_to_copy * KV_DIM * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice);
        }

        // attention scores
        // per head, 64 elements each
        // so total 32 heads
        // Q (num_tok, 2048)
        // K (num_tok, 512)
        // GQA grouping reuses 1 K head per 4 consecutive Q heads
        // Q_head (num_tok, 64)
        // K_head (num_tok, 64)
        // attn_score_head = Q_head * K_head^T / sqrt(64)
        // so: head output dims (num_tok, num_tok)
        // total output (32, num_tok, num_tok)
        for (int i = 0; i < NUM_Q_HEADS; ++i)
        {
            int k_head_idx = i / GQA_Q_TO_K_RATIO;
            __hip_bfloat16 *q_head = q_proj + i * HEAD_DIM;
            __hip_bfloat16 *k_head = k_proj_temp_buf + k_head_idx * HEAD_DIM;
            __hip_bfloat16 *attn_score_head = prefill_attn_scores + prompt_len * prompt_len * i;

            // STUDENT TASK 1: prefill QK = K^T * Q / sqrt(head_dim).
            // The CPU reference and DCU starter are in optimization.*.
            [[maybe_unused]] hipblasStatus_t attn_score_status = student_prefill_qk(
                cublas_handle, &attn_alpha, k_head, KV_DIM,
                q_head, EMBEDDING_LENGTH, &attn_beta,
                attn_score_head, prompt_len, prompt_len);
        }

        student_causal_softmax(prefill_attn_scores, prompt_len, NUM_Q_HEADS);

        // attn scores * V
        // (32, num_tok, num_tok) * (num_tok, 512)
        // GQA - 4 Q heads share 1 V head
        // attn_scores dim (32, num_tok, num_tok)
        // attn_scores head dim (num_tok, num_tok)
        // V dim (num_tok, 512)
        // NUM_V_HEADS is 8 -> 512 / 8 = 64
        // V_head dim (num_tok, 64)
        // output head dim: scores head * V head -> (num_tok, num_tok) * (num_tok, 64) = (num_tok, 64)
        // in total 32 output heads: so (num_tok, 64 * 32) = (num_tok, 2048)
        attn_scores_v = buf_2048_1;
        for (int i = 0; i < NUM_Q_HEADS; ++i)
        {
            int v_head_idx = i / GQA_ATTN_SCORES_TO_V_RATIO;
            // i * prompt_under_prefill.size() * prompt_under_prefill.size(),  because attn scores is (32, num_tok, num_tok)
            __hip_bfloat16 *attn_scores_head = prefill_attn_scores + i * prompt_len * prompt_len;
            __hip_bfloat16 *v_head = v_proj_temp_buf + v_head_idx * HEAD_DIM;
            __hip_bfloat16 *output_attn_scores_head = attn_scores_v + i * HEAD_DIM;

            // STUDENT TASK 2: prefill AV = softmax(QK) * V.
            [[maybe_unused]] hipblasStatus_t attn_score_status = student_prefill_av(
                cublas_handle, &attn_scores_v_alpha, v_head, KV_DIM,
                attn_scores_head, prompt_len, &attn_scores_v_beta,
                output_attn_scores_head, EMBEDDING_LENGTH, prompt_len);
        }

        // output projection, it will be an input for MLP blocks
        // attn_scores_v * w_o^T
        // (num_tok, 2048) * (2048, 2048) -> (num_tok, 2048)
        // same as Q projection, so copy paste
        o_proj = buf_2048_2;
        [[maybe_unused]] hipblasStatus_t o_proj_status = hipblasGemmEx(cublas_handle,
                                                    HIPBLAS_OP_T,
                                                    HIPBLAS_OP_N,
                                                    EMBEDDING_LENGTH,
                                                    prompt_len,
                                                    EMBEDDING_LENGTH,
                                                    &o_proj_alpha,
                                                    weights.w_o[layer],
                                                    HIPBLAS_R_16B,
                                                    EMBEDDING_LENGTH,
                                                    attn_scores_v,
                                                    HIPBLAS_R_16B,
                                                    EMBEDDING_LENGTH,
                                                    &o_proj_beta,
                                                    o_proj,
                                                    HIPBLAS_R_16B,
                                                    EMBEDDING_LENGTH,
                                                    HIPBLAS_R_32F,
                                                    HIPBLAS_GEMM_DEFAULT);

        // (num_tok, 2048) + (num_tok, 2048) -> (num_tok, 2048)
        student_residual_add(hidden_state, o_proj, prompt_len);
        // post attention RMS Norm
        student_rms_norm(hidden_state, rms_norms, weights.post_attn_layernorms[layer],
                         prompt_len, EMBEDDING_LENGTH, 1.0e-5f);

        // SwiGLU time - just MLP + SiLU
        // gate = hidden_state (rms-normed) * mlp_gate_proj ^ T
        // HIDDEN_DIM = 8192
        // (num_tok, 2048) * (2048, 8192) -> (num_tok, 8192)
        // my data is row major so transpose trick
        // gate ^T = (mlp_gate_proj ^ T)^T * hidden_state^T
        // gate ^T = mlp_gate_proj * hidden_state^T
        // (num_tok, 8192)^T = (8192, 2048) * (2048, num_tok)
        // but data is perceived as column major so I need to transpose mlp_gate_proj
        // to make it work
        // m 8192 n num_tok k 2048 lda 2048 ldb 2048 ldc 8192
        

        // STUDENT TASK 3: complete the SwiGLU MLP (gate, up, SiLU, down).
        down = buf_2048_2;
        student_mlp_projection(cublas_handle,
                               weights.mlp_gate_proj[layer],
                               weights.mlp_up_proj[layer],
                               weights.mlp_down_proj[layer],
                               rms_norms, gate, up, down,
                               prompt_len, EMBEDDING_LENGTH, HIDDEN_DIM);

        // (num_tok, 2048) + (num_tok, 2048) -> (num_tok, 2048)
        student_residual_add(hidden_state, down, prompt_len);
    }
    student_rms_norm(hidden_state, rms_norms, weights.norm, prompt_len,
                     EMBEDDING_LENGTH, 1.0e-5f);

    // logits = rms_norms * weights.embed_tokens^T
    // dim rms_norms: (num_tok, 2048), dim embed_tokens: (128256, 2048)
    // logits dim = (num_tok, 2048) * (2048, 128256) = (num_tok, 128256) => m = num_tok, n = 128256, k = 2048
    // I leave this comment above because it shows a bug in my thinking
    // because I use the cublas trick, logits are transposed so m and n should be swapped
    // so m 128256, n num_tok
    // data is row major so we treat it as transposed and use the trick
    // logits^T = ((weights.embed_tokens^T)^T * rms_norms^T
    // logits^T = weights.embed_tokens * rms_norms^T
    // so we need to transpose embed_tokens, because rms_norms already
    // appears to cublas as transposed
    // lda = 2048, ldb = 2048, ldc = 128256

    [[maybe_unused]] hipblasStatus_t embed_status = hipblasGemmEx(cublas_handle,
                                               HIPBLAS_OP_T,
                                               HIPBLAS_OP_N,
                                               VOCAB_SIZE,
                                               prompt_len,
                                               EMBEDDING_LENGTH,
                                               &embed_alpha,
                                               weights.embed_tokens,
                                               HIPBLAS_R_16B,
                                               EMBEDDING_LENGTH,
                                               rms_norms,
                                               HIPBLAS_R_16B,
                                               EMBEDDING_LENGTH,
                                               &embed_beta,
                                               embed_proj,
                                               HIPBLAS_R_16B,
                                               VOCAB_SIZE,
                                               HIPBLAS_R_32F,
                                               HIPBLAS_GEMM_DEFAULT);

    hipMemcpy(embed_proj_cpu.data(), embed_proj, sizeof(__hip_bfloat16) * prompt_len * VOCAB_SIZE, hipMemcpyDeviceToHost);
    // argmax to get the output token
    // TODO: write a proper kernel for it
    // for now just a simple CPU function
    int last_token_offset = (prompt_len - 1) * VOCAB_SIZE;
    float max_token = (float)embed_proj_cpu[last_token_offset];
    int max_token_idx = 0;
    for (int token_idx = 0; token_idx < VOCAB_SIZE; ++token_idx)
    {
        if ((float)embed_proj_cpu[token_idx + last_token_offset] > max_token)
        {
            max_token = embed_proj_cpu[token_idx + last_token_offset];
            max_token_idx = token_idx;
        }
    }
    std::cout << "Output token: " << (float)max_token << ", token index: " << std::to_string(max_token_idx) << std::endl;

    generated_tokens[slot].push_back(max_token_idx);
    last_generated_tokens[slot] = max_token_idx;
    current_prompt_len[slot] = prompt_len;

    // synchronize state of block_table with block_table_gpu
    // TODO: do it more clever and not copy full table unnecessarily
    hipMemcpy(block_table_gpu, block_table.data(), MAX_SEQUENCES * N_LAYERS * MAX_BLOCKS_PER_SEQ * sizeof(int), hipMemcpyHostToDevice);
}

// 程序入口：解析 --mode 参数，加载权重，执行 benchmark，输出评分
int main(int argc, char *argv[])
{
    // Parse --mode argument: smoke | prefill | decode | all (default: prefill).
    // `cpu-smoke` is retained as a compatibility alias for older scripts.
    std::string bench_mode = "prefill";
    double s1_score = 0.0;
    double s1_ttft_256_ms = 0.0;
    double decode_b1_total_ms = 0.0;
    for (int i = 1; i < argc - 1; ++i) {
        if (std::string(argv[i]) == "--mode") {
            bench_mode = argv[i + 1];
        }
    }
    if (bench_mode != "smoke" && bench_mode != "prefill" &&
        bench_mode != "decode" && bench_mode != "all" &&
        bench_mode != "cpu-smoke") {
        std::cerr << "Unknown mode: " << bench_mode
                  << ". Use smoke|prefill|decode|all\n";
        return 1;
    }
    std::cout << "Benchmark mode: " << bench_mode << std::endl;

#if defined(USE_HIP) || defined(QDU_CPU)
    if (bench_mode == "smoke" || bench_mode == "cpu-smoke" || bench_mode == "all") {
        std::cout << "Running optimization correctness checks...\n";
        if (run_optimization_correctness() != 0) {
            std::cerr << "Benchmark stopped: optimization correctness failed.\n";
            return 1;
        }
    }
#endif

    hipblasHandle_t cublas_handle;
    hipblasStatus_t status = hipblasCreate(&cublas_handle);
    if (status != HIPBLAS_STATUS_SUCCESS)
    {
        std::cerr << "cuBLAS init failed, status: " << status << "\n";
        return 1;
    }

    Weights weights{};
    if (loadWeights(weights) != 0)
    {
        return 1;
    }

    // Frequency initialization
    init_rope_frequencies(HEAD_DIM, MAX_SEQ_LEN, 500000.0f, 32.0f, 1.0f, 4.0f, 8192);

    // allocator for pagedattn
    __hip_bfloat16 *kv_cache;
    hipMalloc(&kv_cache, KV_CACHE_SIZE_BYTES);
    std::vector<int> free_blocks(NUM_BLOCKS);
    std::iota(free_blocks.begin(), free_blocks.end(), 0);
    std::vector<int> block_table(MAX_SEQUENCES * N_LAYERS * MAX_BLOCKS_PER_SEQ, -1);
    int *block_table_gpu;
    hipMalloc(&block_table_gpu, MAX_SEQUENCES * N_LAYERS * MAX_BLOCKS_PER_SEQ * sizeof(int));

    // Prompt queue (used by Scene 1/2 which load their own prompts from JSON)
    // Header print for benchmark info
    std::cout << "\n=== Performance Benchmark ===" << std::endl;
    std::cout << "MAX_BATCH_SIZE=" << MAX_BATCH_SIZE
              << "  MAX_PROMPT_LEN=" << MAX_PROMPT_LEN
              << "  MAX_NEW_TOKENS=" << MAX_NEW_TOKENS_GENERATED
              << std::endl << std::endl;

    // needed to provide contiguous data for decode
    std::vector<int> active_slots;
    std::vector<int> active_tokens;

    int *gpu_active_slots;
    hipMalloc(&gpu_active_slots, MAX_BATCH_SIZE * sizeof(int));
    int *gpu_seq_lens;
    hipMalloc(&gpu_seq_lens, MAX_BATCH_SIZE * sizeof(int));

    // TODO: recalculate input_tokens_size and prompt_lengths always when there is a change to prompt_under_prefill
    // TODO: right now I handle input manually, it's the least interesting part, will come back to it when continuous batching and pagedattn works

    std::vector<int> prompt;
    [[maybe_unused]] int prompt_len;
    int *gpu_input_tokens;
    hipMalloc(&gpu_input_tokens, MAX_PROMPT_LEN * sizeof(int));
    __hip_bfloat16 *input_embeddings;
    hipMalloc(&input_embeddings, MAX_PROMPT_LEN * sizeof(__hip_bfloat16) * EMBEDDING_LENGTH);

    __hip_bfloat16 *hidden_state;
    hipMalloc(&hidden_state, MAX_BUFFER_SIZE * sizeof(__hip_bfloat16) * EMBEDDING_LENGTH);

    __hip_bfloat16 *rms_norms;
    hipMalloc(&rms_norms, MAX_BUFFER_SIZE * sizeof(__hip_bfloat16) * EMBEDDING_LENGTH);

    __hip_bfloat16 *buf_2048_1; // shared between q_proj and attn_scores_v
    hipMalloc(&buf_2048_1, MAX_BUFFER_SIZE * sizeof(__hip_bfloat16) * EMBEDDING_LENGTH);
    __hip_bfloat16 *q_proj;
    float q_proj_alpha = 1.0f;
    float q_proj_beta = 0.0f;

    // K and V cache
    __hip_bfloat16 *k_proj_temp_buf;
    hipMalloc(&k_proj_temp_buf, MAX_PROMPT_LEN * KV_DIM * sizeof(__hip_bfloat16));

    __hip_bfloat16 *v_proj_temp_buf;
    hipMalloc(&v_proj_temp_buf, MAX_PROMPT_LEN * KV_DIM * sizeof(__hip_bfloat16));

    float k_proj_alpha = 1.0f;
    float k_proj_beta = 0.0f;

    float v_proj_alpha = 1.0f;
    float v_proj_beta = 0.0f;

    __hip_bfloat16 *prefill_attn_scores;
    hipMalloc(&prefill_attn_scores, MAX_PROMPT_LEN * MAX_PROMPT_LEN * sizeof(__hip_bfloat16) * NUM_Q_HEADS);
    float attn_alpha = 1.0f / 8.0f;
    float attn_beta = 0.0f;

    __hip_bfloat16 *attn_scores_v;
    float attn_scores_v_alpha = 1.0f;
    float attn_scores_v_beta = 0.0f;

    __hip_bfloat16 *buf_2048_2; // shared between o_proj and down
    hipMalloc(&buf_2048_2, MAX_BUFFER_SIZE * sizeof(__hip_bfloat16) * EMBEDDING_LENGTH);
    __hip_bfloat16 *o_proj;
    float o_proj_alpha = 1.0f;
    float o_proj_beta = 0.0f;

    __hip_bfloat16 *gate;
    hipMalloc(&gate, MAX_BUFFER_SIZE * sizeof(__hip_bfloat16) * HIDDEN_DIM);
    float gate_alpha = 1.0f;
    float gate_beta = 0.0f;

    __hip_bfloat16 *up;
    hipMalloc(&up, MAX_BUFFER_SIZE * sizeof(__hip_bfloat16) * HIDDEN_DIM);
    float up_alpha = 1.0f;
    float up_beta = 0.0f;

    __hip_bfloat16 *down;
    float down_alpha = 1.0f;
    float down_beta = 0.0f;

    __hip_bfloat16 *embed_proj;
    hipMalloc(&embed_proj, sizeof(__hip_bfloat16) * MAX_BUFFER_SIZE * VOCAB_SIZE);
    float embed_alpha = 1.0f;
    float embed_beta = 0.0f;

    std::vector<__hip_bfloat16> embed_proj_cpu;
    embed_proj_cpu.resize(MAX_BUFFER_SIZE * VOCAB_SIZE);
    // decode-only allocation
    int *gpu_last_tokens;
    hipMalloc(&gpu_last_tokens, MAX_BATCH_SIZE * sizeof(int));
    // TODO: move argmax to GPU and get rid of these CPU<->GPU tokens moves

    // reused temporary buffers for K and V cache computation during decode
    __hip_bfloat16 *k_proj_batched_buffer;
    hipMalloc(&k_proj_batched_buffer, MAX_BATCH_SIZE * sizeof(__hip_bfloat16) * KV_DIM);

    __hip_bfloat16 *v_proj_batched_buffer;
    hipMalloc(&v_proj_batched_buffer, MAX_BATCH_SIZE * sizeof(__hip_bfloat16) * KV_DIM);

    // ── Warmup pass ──────────────────────────────────────────────────────────────
    // Run a short dummy prefill to trigger DCU JIT kernel compilation.
    // No decode steps needed - prefill alone touches all the GEMM, attention,
    // and custom kernels we need to warm up.
    {
        std::cout << "Warming up " << (bench_mode == "smoke" || bench_mode == "cpu-smoke" ? "reference/device backend" : "device kernels") << "..." << std::flush;

        // Save and restore block_table / free_blocks state
        std::vector<int> saved_block_table = block_table;
        std::vector<int> saved_free_blocks  = free_blocks;

        std::vector<bool>  w_free(MAX_BATCH_SIZE, true);
        std::vector<std::vector<int>> w_gen(MAX_BATCH_SIZE);
        std::vector<int>   w_last(MAX_BATCH_SIZE, 0);
        std::vector<int>   w_plen(MAX_BATCH_SIZE, 0);

        // Dummy prompt: Llama chat header + 25 filler tokens + footer
        std::queue<std::vector<int>> wq;
        wq.push({128000,128006,882,128007,271,
                 9470,374,279,6617,1917,13,578,8522,9575,4028,
                 279,11478,374,1664,2728,323,6975,374,2628,1023,
                 128009,128006,78191,128007,271});

        std::vector<int> w_prompt;
        int w_plen_out = 0;
        prefill(w_prompt, wq, w_plen_out, w_free, 0,
                gpu_input_tokens, input_embeddings, weights, hidden_state,
                rms_norms, q_proj, buf_2048_1, cublas_handle,
                q_proj_alpha, q_proj_beta, k_proj_alpha, k_proj_beta,
                v_proj_alpha, v_proj_beta, prefill_attn_scores,
                attn_alpha, attn_beta, attn_scores_v,
                attn_scores_v_alpha, attn_scores_v_beta,
                o_proj, buf_2048_2, o_proj_alpha, o_proj_beta,
                gate_alpha, gate_beta, gate, up_alpha, up_beta, up,
                down, down_alpha, down_beta, embed_alpha, embed_beta,
                embed_proj, embed_proj_cpu, w_gen, w_last, w_plen,
                k_proj_temp_buf, v_proj_temp_buf,
                block_table, block_table_gpu, free_blocks, kv_cache);
        hipDeviceSynchronize();

        // Restore clean state for real benchmark
        block_table = saved_block_table;
        free_blocks  = saved_free_blocks;
        hipMemcpy(block_table_gpu, block_table.data(),
            MAX_SEQUENCES * N_LAYERS * MAX_BLOCKS_PER_SEQ * sizeof(int),
            hipMemcpyHostToDevice);

        std::cout << " done." << std::endl;
    }
    // ── End warmup ────────────────────────────────────────────────────────────────

    if (bench_mode == "smoke" || bench_mode == "cpu-smoke") {
        std::cout << "Smoke inference completed (16 layers, 31-token prompt).\n";
        free_rope_frequencies();
        return 0;
    }


    // ══════════════════════════════════════════════════════════════════════════
    // SCENE 1: prefill mode — single-request serial, pure prefill TTFT
    // ══════════════════════════════════════════════════════════════════════════
    if (bench_mode == "prefill" || bench_mode == "all") {
        std::cout << "\n=== Scene 1: Prefill Performance (batch=1, serial) ===" << std::endl;
        std::cout << std::left
                  << std::setw(6)  << "#"
                  << std::setw(7)  << "Len"
                  << std::setw(14) << "Group"
                  << std::setw(11) << "TTFT(ms)"
                  << std::setw(14) << "PFthru(tok/s)"
                  << std::setw(6)  << "Out"
                  << "\n" << std::string(58, '-') << std::endl;

        // Load prompts same as batch mode
        // Scene 1: en-QA only, lengths covering short, medium, and long prompts.
        // The 7800-token stress case is intentionally excluded from scoring.
        std::vector<int> en_lengths = {16, 32, 64, 128, 256, 512, 1024, 2048, 3900};

        std::ifstream jf1("bench_prompts.json");
        if (!jf1.is_open()) { std::cerr << "Cannot open bench_prompts.json\n"; return 1; }
        std::string jc1((std::istreambuf_iterator<char>(jf1)), std::istreambuf_iterator<char>());
        jf1.close();
        json jp1 = json::parse(jc1);

        struct S1Entry { std::vector<int> tokens; std::string group; int target_len; };
        std::vector<S1Entry> s1_prompts;
        for (int l : en_lengths) {
            auto& a = jp1["en"][std::to_string(l)];
            std::vector<int> p; for(auto&v:a)p.push_back(v.get<int>());
            s1_prompts.push_back({p,"en-QA",l});
        }

        constexpr int PREFILL_REPEATS = 1;
        int s1_count = 0;
        double s1_pfthr_256 = 0, s1_pfthr_1024 = 0, s1_pfthr_3900 = 0;
        for (auto& entry : s1_prompts) {
            std::vector<double> ttft_samples;
            ttft_samples.reserve(PREFILL_REPEATS);
            for (int repeat = 0; repeat < PREFILL_REPEATS; ++repeat) {
                // Reset KV state for every repeat so measurements are independent.
                std::fill(block_table.begin(), block_table.end(), -1);
                hipMemcpy(block_table_gpu, block_table.data(),
                    MAX_SEQUENCES * N_LAYERS * MAX_BLOCKS_PER_SEQ * sizeof(int), hipMemcpyHostToDevice);
                std::iota(free_blocks.begin(), free_blocks.end(), 0);

                std::queue<std::vector<int>> sq;
                sq.push(entry.tokens);
                std::vector<bool> s_free(MAX_BATCH_SIZE, true);
                std::vector<std::vector<int>> s_gen(MAX_BATCH_SIZE);
                std::vector<int> s_last(MAX_BATCH_SIZE, 0);
                std::vector<int> s_plen(MAX_BATCH_SIZE, 0);
                std::vector<int> s_prompt_out;
                int s_prompt_len = 0;

                hipDeviceSynchronize();
                auto t_start = Clock::now();
                prefill(s_prompt_out, sq, s_prompt_len, s_free, 0,
                        gpu_input_tokens, input_embeddings, weights, hidden_state,
                        rms_norms, q_proj, buf_2048_1, cublas_handle,
                        q_proj_alpha, q_proj_beta, k_proj_alpha, k_proj_beta,
                        v_proj_alpha, v_proj_beta, prefill_attn_scores,
                        attn_alpha, attn_beta, attn_scores_v,
                        attn_scores_v_alpha, attn_scores_v_beta,
                        o_proj, buf_2048_2, o_proj_alpha, o_proj_beta,
                        gate_alpha, gate_beta, gate, up_alpha, up_beta, up,
                        down, down_alpha, down_beta, embed_alpha, embed_beta,
                        embed_proj, embed_proj_cpu, s_gen, s_last, s_plen,
                        k_proj_temp_buf, v_proj_temp_buf,
                        block_table, block_table_gpu, free_blocks, kv_cache);
                hipDeviceSynchronize();
                auto t_end = Clock::now();
                ttft_samples.push_back(std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count() / 1000.0);
            }

            double ttft_ms = median_ms(ttft_samples);
            double pf_thru = entry.tokens.size() / (ttft_ms / 1000.0);

            if (entry.target_len == 256)  s1_pfthr_256  = pf_thru;
            if (entry.target_len == 1024) s1_pfthr_1024 = pf_thru;
            if (entry.target_len == 3900) s1_pfthr_3900 = pf_thru;
            if (entry.target_len == 256) s1_ttft_256_ms = ttft_ms;
            s1_count++;
            std::cout << std::fixed << std::left
                      << std::setw(6)  << s1_count
                      << std::setw(7)  << (int)entry.tokens.size()
                      << std::setw(14) << entry.group
                      << std::setw(11) << std::setprecision(1) << ttft_ms
                      << std::setw(14) << std::setprecision(0) << pf_thru
                      << std::setw(6)  << 1
                      << std::endl;
        }
        std::cout << std::string(58, '-') << std::endl;
        std::cout << "  (* = scoring point)" << std::endl;

        // ── Scene 1 score: weighted PFthru across 3 lengths, 60pt max ──────────
        // Full score is calibrated at 30000 tok/s weighted average.
        double weighted_pfthru = 0.30 * s1_pfthr_256
                              + 0.35 * s1_pfthr_1024
                              + 0.35 * s1_pfthr_3900;
        std::cout << "  PFthru@256  = " << std::setprecision(0) << s1_pfthr_256  << " tok/s (w=30%)" << std::endl;
        std::cout << "  PFthru@1024 = " << s1_pfthr_1024 << " tok/s (w=35%)" << std::endl;
        std::cout << "  PFthru@3900 = " << s1_pfthr_3900 << " tok/s (w=35%)" << std::endl;
        std::cout << "  Weighted PFthru = " << weighted_pfthru << " tok/s" << std::endl;
        s1_score = std::min(60.0, weighted_pfthru / 30000.0 * 60.0);
        std::cout << "  Prefill score: " << std::setprecision(1)
                  << s1_score << " / 60  [baseline 30000 tok/s]" << std::endl;
        std::cout << "  Measurement: " << PREFILL_REPEATS << " run per prompt\n";
        if (bench_mode == "prefill") {
            std::cout << "\nOk bye!\n";
            hipblasDestroy(cublas_handle);
            hipDeviceSynchronize();
            return 0;
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // SCENE 2: decode mode — fixed prompt=256, vary batch size 1/2/4/8
    // ══════════════════════════════════════════════════════════════════════════
    if (bench_mode == "decode" || bench_mode == "all") {
        std::cout << "\n=== Scene 2: Decode Performance (prompt=256 tokens, vary batch size) ===" << std::endl;

        // Load en-QA 256 as the fixed prompt
        std::ifstream jf2("bench_prompts.json");
        if (!jf2.is_open()) { std::cerr << "Cannot open bench_prompts.json\n"; return 1; }
        std::string jc2((std::istreambuf_iterator<char>(jf2)), std::istreambuf_iterator<char>());
        jf2.close();
        json jp2 = json::parse(jc2);
        auto& arr256 = jp2["en"]["256"];
        std::vector<int> prompt256;
        for (auto& v : arr256) prompt256.push_back(v.get<int>());

        std::cout << std::left
                  << std::setw(12) << "BatchSize"
                  << std::setw(12) << "TPOT(ms)"
                  << std::setw(16) << "Thru(tok/s)"
                  << std::setw(16) << "Speedup vs B=1"
                  << "\n" << std::string(56, '-') << std::endl;

        double tpot_b1 = 0;
        std::vector<std::pair<int,double>> bs_thru_map; // {batch_size, throughput}
        constexpr int DECODE_REPEATS = 1;
        // Measure single-request latency and high-batch throughput endpoints.
        for (int bs : {1, 8}) {
            constexpr int n_decode_steps = MAX_NEW_TOKENS_GENERATED;
            std::vector<double> decode_samples;
            decode_samples.reserve(DECODE_REPEATS);
            for (int repeat = 0; repeat < DECODE_REPEATS; ++repeat) {
            // Reset state
            std::fill(block_table.begin(), block_table.end(), -1);
            hipMemcpy(block_table_gpu, block_table.data(), MAX_SEQUENCES * N_LAYERS * MAX_BLOCKS_PER_SEQ * sizeof(int), hipMemcpyHostToDevice);
            std::iota(free_blocks.begin(), free_blocks.end(), 0);

            std::vector<bool>  bs_free(MAX_BATCH_SIZE, true);
            std::vector<std::vector<int>> bs_gen(MAX_BATCH_SIZE);
            std::vector<int>   bs_last(MAX_BATCH_SIZE, 0);
            std::vector<int>   bs_plen(MAX_BATCH_SIZE, 0);

            // Prefill all bs slots with the same prompt
            for (int slot = 0; slot < bs; ++slot) {
                std::queue<std::vector<int>> bsq;
                bsq.push(prompt256);
                std::vector<int> bp_out; int bp_len = 0;
                prefill(bp_out, bsq, bp_len, bs_free, slot,
                        gpu_input_tokens, input_embeddings, weights, hidden_state,
                        rms_norms, q_proj, buf_2048_1, cublas_handle,
                        q_proj_alpha, q_proj_beta, k_proj_alpha, k_proj_beta,
                        v_proj_alpha, v_proj_beta, prefill_attn_scores,
                        attn_alpha, attn_beta, attn_scores_v,
                        attn_scores_v_alpha, attn_scores_v_beta,
                        o_proj, buf_2048_2, o_proj_alpha, o_proj_beta,
                        gate_alpha, gate_beta, gate, up_alpha, up_beta, up,
                        down, down_alpha, down_beta, embed_alpha, embed_beta,
                        embed_proj, embed_proj_cpu, bs_gen, bs_last, bs_plen,
                        k_proj_temp_buf, v_proj_temp_buf,
                        block_table, block_table_gpu, free_blocks, kv_cache);
            }
            hipDeviceSynchronize();

            // Decode 100 steps, time from step 2 (skip first)
            auto t_decode_start = Clock::now();
            for (int step = 0; step < n_decode_steps; ++step) {
                std::vector<int> act_slots, act_tokens;
                for (int s = 0; s < bs; ++s) { act_slots.push_back(s); act_tokens.push_back(bs_last[s]); }
                int num_act = bs;
                hipMemcpy(gpu_last_tokens,  act_tokens.data(), num_act * sizeof(int), hipMemcpyHostToDevice);
                hipMemcpy(gpu_active_slots, act_slots.data(),  num_act * sizeof(int), hipMemcpyHostToDevice);
                std::vector<int> slens(num_act);
                for (int s = 0; s < num_act; ++s) slens[s] = bs_plen[act_slots[s]] + 1 + step;
                hipMemcpy(gpu_seq_lens, slens.data(), num_act * sizeof(int), hipMemcpyHostToDevice);

                student_embedding_gather_decode(gpu_last_tokens, num_act, hidden_state, weights.embed_tokens);
                for (int layer = 0; layer < N_LAYERS; ++layer) {
                    student_rms_norm(hidden_state, rms_norms, weights.input_layernorm[layer],
                                     num_act, EMBEDDING_LENGTH, 1.0e-5f);
                    q_proj = buf_2048_1;
                    // STUDENT TASK 0: batched Q/K/V projections.
                    student_qkv_projection(cublas_handle,
                                           weights.w_q[layer], weights.w_k[layer], weights.w_v[layer],
                                           rms_norms, q_proj, k_proj_batched_buffer,
                                           v_proj_batched_buffer, num_act, EMBEDDING_LENGTH, KV_DIM);
                    for (int s = 0; s < num_act; ++s) {
                        student_rope_decode(&q_proj[s * EMBEDDING_LENGTH], bs_plen[act_slots[s]] + step, EMBEDDING_LENGTH);
                        student_rope_decode(k_proj_batched_buffer + s * KV_DIM, bs_plen[act_slots[s]] + step, KV_DIM);
                    }
                    for (int s = 0; s < num_act; ++s) {
                        int aslot = act_slots[s]; int seq_len = bs_plen[aslot] + step;
                        int lbi = seq_len / BLOCK_SIZE, tib = seq_len % BLOCK_SIZE;
                        if (tib == 0) { int pb = free_blocks.back(); free_blocks.pop_back(); block_table[aslot * N_LAYERS * MAX_BLOCKS_PER_SEQ + layer * MAX_BLOCKS_PER_SEQ + lbi] = pb; }
                        __hip_bfloat16 *kcp = (__hip_bfloat16*)((char*)kv_cache + (size_t)block_table[aslot*N_LAYERS*MAX_BLOCKS_PER_SEQ+layer*MAX_BLOCKS_PER_SEQ+lbi]*BLOCK_BYTES + (size_t)tib*KV_DIM*sizeof(__hip_bfloat16));
                        hipMemcpy(kcp, k_proj_batched_buffer + s*KV_DIM, KV_DIM*sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice);
                        __hip_bfloat16 *vcp = (__hip_bfloat16*)((char*)kv_cache + (size_t)block_table[aslot*N_LAYERS*MAX_BLOCKS_PER_SEQ+layer*MAX_BLOCKS_PER_SEQ+lbi]*BLOCK_BYTES + V_OFFSET + (size_t)tib*KV_DIM*sizeof(__hip_bfloat16));
                        hipMemcpy(vcp, v_proj_batched_buffer + s*KV_DIM, KV_DIM*sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice);
                    }
                    hipMemcpy(block_table_gpu, block_table.data(), MAX_SEQUENCES*N_LAYERS*MAX_BLOCKS_PER_SEQ*sizeof(int), hipMemcpyHostToDevice);
                    // STUDENT TASK 4 (advanced): the same paged decode
                    // attention path for a batch of active sequences.
                    student_paged_attention(layer, num_act, q_proj, kv_cache, block_table_gpu, gpu_seq_lens, gpu_active_slots, buf_2048_1);
                    auto ow = buf_2048_2;
                    hipblasGemmEx(cublas_handle, HIPBLAS_OP_T, HIPBLAS_OP_N, EMBEDDING_LENGTH, num_act, EMBEDDING_LENGTH, &o_proj_alpha, weights.w_o[layer], HIPBLAS_R_16B, EMBEDDING_LENGTH, buf_2048_1, HIPBLAS_R_16B, EMBEDDING_LENGTH, &o_proj_beta, ow, HIPBLAS_R_16B, EMBEDDING_LENGTH, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT);
                    student_residual_add(hidden_state, ow, num_act);
                    student_rms_norm(hidden_state, rms_norms, weights.post_attn_layernorms[layer],
                                     num_act, EMBEDDING_LENGTH, 1.0e-5f);
                    auto dw = buf_2048_2;
                    // STUDENT TASK 3: batched SwiGLU MLP.
                    student_mlp_projection(cublas_handle,
                                           weights.mlp_gate_proj[layer], weights.mlp_up_proj[layer],
                                           weights.mlp_down_proj[layer], rms_norms,
                                           gate, up, dw, num_act, EMBEDDING_LENGTH, HIDDEN_DIM);
                    student_residual_add(hidden_state, dw, num_act);
                }
                // Argmax (simplified, just to advance state)
                hipblasGemmEx(cublas_handle, HIPBLAS_OP_T, HIPBLAS_OP_N, VOCAB_SIZE, num_act, EMBEDDING_LENGTH, &embed_alpha, weights.embed_tokens, HIPBLAS_R_16B, EMBEDDING_LENGTH, rms_norms, HIPBLAS_R_16B, EMBEDDING_LENGTH, &embed_beta, embed_proj, HIPBLAS_R_16B, VOCAB_SIZE, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT);
                hipMemcpy(embed_proj_cpu.data(), embed_proj, sizeof(__hip_bfloat16)*num_act*VOCAB_SIZE, hipMemcpyDeviceToHost);
                for (int s = 0; s < num_act; ++s) {
                    float mx = (float)embed_proj_cpu[s*VOCAB_SIZE]; int mxi = 0;
                    for (int t = 0; t < VOCAB_SIZE; ++t) if ((float)embed_proj_cpu[s*VOCAB_SIZE+t]>mx){mx=(float)embed_proj_cpu[s*VOCAB_SIZE+t];mxi=t;}
                    bs_last[act_slots[s]] = mxi;
                }
            }
            hipDeviceSynchronize();
            auto t_decode_end = Clock::now();

            double repeat_total_ms = std::chrono::duration_cast<std::chrono::microseconds>(t_decode_end - t_decode_start).count() / 1000.0;
            decode_samples.push_back(repeat_total_ms);
            }

            double total_ms = median_ms(decode_samples);
            double tpot_ms = total_ms / n_decode_steps;
            double thru = (bs * n_decode_steps) / (total_ms / 1000.0);
            if (bs == 1) {
                tpot_b1 = tpot_ms;
                decode_b1_total_ms = total_ms;
            }
            // Collect throughput for equal-weight batch=1 and batch=8 scoring.
            bs_thru_map.push_back({bs, thru});
            double speedup = tpot_b1 > 0 ? (bs * tpot_b1) / tpot_ms : 1.0; // throughput speedup

            std::cout << std::fixed << std::left
                      << std::setw(12) << bs
                      << std::setw(12) << std::setprecision(2) << tpot_ms
                      << std::setw(16) << std::setprecision(1) << thru
                      << std::setw(16) << std::setprecision(2) << speedup
                      << std::endl;
        }
        std::cout << "\nNote: TPOT = ms per decode step for the whole batch." << std::endl;
        std::cout << "      Throughput = total tokens/s across all sequences." << std::endl;
        std::cout << "      Each batch size uses " << DECODE_REPEATS << " run." << std::endl;

        // ── Scene 2 score: equal-weight decode throughput (20pt) ────────────
        // Batch=1 represents latency; batch=8 represents high-concurrency throughput.
        double batch1_thru = 0.0, batch8_thru = 0.0;
        for (const auto& p : bs_thru_map) {
            std::cout << "  Decode thru@batch" << p.first << " = "
                      << std::fixed << std::setprecision(1) << p.second
                      << " tok/s" << std::endl;
            if (p.first == 1) batch1_thru = p.second;
            if (p.first == 8) batch8_thru = p.second;
        }
        double equal_weight_thru = (batch1_thru + batch8_thru) / 2.0;
        double s2_score = std::min(20.0, equal_weight_thru / 500.0 * 20.0);
        std::cout << "  Equal-weight decode throughput = " << equal_weight_thru << " tok/s" << std::endl;
        std::cout << "  Scene 2 score: " << std::setprecision(1)
                  << s2_score << " / 20  [baseline 500 tok/s]" << std::endl;

        if (bench_mode == "all") {
            double e2e_thru = 0.0;
            if (s1_ttft_256_ms > 0.0 && decode_b1_total_ms > 0.0) {
                e2e_thru = (256.0 + MAX_NEW_TOKENS_GENERATED) /
                           ((s1_ttft_256_ms + decode_b1_total_ms) / 1000.0);
            }
            double e2e_score = std::min(20.0, e2e_thru / 500.0 * 20.0);
            std::cout << "\n" << std::string(50, '=') << std::endl;
            std::cout << "Prefill score: " << std::setprecision(1) << s1_score << " / 60" << std::endl;
            std::cout << "Decode score: " << s2_score << " / 20" << std::endl;
            std::cout << "End-to-end throughput: " << std::setprecision(1) << e2e_thru << " tok/s" << std::endl;
            std::cout << "End-to-end score: " << e2e_score << " / 20" << std::endl;
            std::cout << "FINAL SCORE: " << (s1_score + s2_score + e2e_score) << " / 100" << std::endl;
            std::cout << std::string(50, '=') << std::endl;
        } else {
            std::cout << "\nDecode score: " << std::setprecision(1) << s2_score << " / 20" << std::endl;
        }
        std::cout << "\nOk bye!\n";
        hipblasDestroy(cublas_handle);
        hipDeviceSynchronize();
        return 0;
    }

    // ══════════════════════════════════════════════════════════════════════════
    return 0;
}
