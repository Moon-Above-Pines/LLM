# qdu-vllm DCU 移植与优化题

这是一个简化的 LLM 推理引擎。题目的目标是让你把 CPU 参考实现移植到 DCU，并进一步使用 HIP、HIPBLAS 和必要的 kernel 优化推理性能。

工程已经提供了可以运行的参考版本。你不需要从头实现完整推理引擎，也不需要重新编写 CPU 代码。你需要阅读 CPU 参考实现，然后修改 `src/optimization.cu` 中的学生接口。

## 1. 任务目标

每个任务都有一个固定的 `student_*` 函数。初始版本为了保证工程可以运行，会把设备数据拷回 CPU，用 CPU 完成计算，再把结果拷回设备。这种实现功能正确但速度很慢。

你的工作是逐步将这些函数改成真正的 DCU 实现：

- 使用 HIP kernel 实现逐元素计算、归约和 attention。
- 使用 HIPBLAS 实现矩阵乘法。
- 减少不必要的 host/device 数据传输。
- 合并 kernel、改善访存和线程布局。
- 在保证正确性的前提下提升 prefill、decode 和端到端性能。

## 2. 文件说明

| 文件 | 用途 | 是否修改 |
| --- | --- | --- |
| `src/optimization.cu` | 学生实现文件，包含 TASK 0–10 的 DCU 接口 | **允许修改** |
| `src/optimization.cuh` | 学生接口声明、参数顺序和数据布局 | 只读 |
| `src/optimization_cpu.cpp` | 与任务一一对应的 CPU 参考实现 | 只读 |
| `src/kernels.cu` | 工程已有的通用 HIP kernel 和运行时辅助函数 | 只读 |
| `src/kernels_cpu.cpp` | CPU 后端的通用实现 | 只读 |
| `src/main.cpp` | 完整推理流程、KV cache 和性能 benchmark | 只读 |
| `tests/optimization_correctness.cpp` | 不加载模型的逐任务小规模正确性测试 | 只读 |
| `CMakeLists.txt` | CPU/DCU 构建配置 | 只读 |
| `model.safetensors` | 推理使用的模型权重 | 不提交修改 |

最终提交时，通常只需要提交修改后的 `src/optimization.cu`。评测端会使用原始工程中的其他文件重新编译。

## 3. 修改规则

**本题只允许修改 `src/optimization.cu`。其他所有代码文件均不可修改。**

包括 `src/main.cpp`、`src/optimization.cuh`、`src/optimization_cpu.cpp`、`src/kernels.cu`、`src/kernels_cpu.cpp`、`tests/optimization_correctness.cpp`、`CMakeLists.txt` 和其他工程代码在内，均必须保持原样。评测时会使用标准工程文件检查提交内容；修改其他文件不属于有效提交。

允许：

- 修改 `src/optimization.cu` 中已有的 `student_*` 函数。
- 在 `src/optimization.cu` 中增加 `__global__` kernel、设备函数、辅助函数和必要的常量。
- 使用 HIP runtime API 和 HIPBLAS API。
- 为了调试，在本地暂时增加日志或计时；提交前应删除大量调试输出。

必须遵守：

- 保留 `src/optimization.cuh` 中的函数签名。
- 保留函数的输入输出语义和内存布局。
- 不修改 `main.cpp`、`optimization.cuh`、CPU 参考代码和正确性测试来绕过测试。
- 不改变任务接口的参数顺序、leading dimension 或矩阵维度。
- 不把正确性检查删除或改成总是通过。

最终提交的代码文件只能是 `src/optimization.cu`，不得附带对其他代码文件的修改。答辩 PPT 是另外需要提交的材料，不属于工程代码文件。

初始 fallback 中的 `hipMemcpy` 是教学用参考实现。移植完成后，目标是让数据尽可能留在 DCU 上；不能只把 CPU 代码换一个函数名继续运行。

## 4. 任务列表

### TASK 0：SwiGLU / SiLU gate

接口：`student_silu_gate`

对每个元素执行：

```text
gate[i] = SiLU(gate[i]) * up[i]
SiLU(x) = x / (1 + exp(-x))
```

输入和输出都是按 token 连续排列的 bfloat16 矩阵，大小为 `tokens * hidden_dim`。适合使用一个逐元素 HIP kernel。

### TASK 1：RMSNorm

接口：`student_rms_norm`

每个 token 独立计算：

```text
scale = 1 / sqrt(sum(x[j] * x[j]) / embed_dim + epsilon)
output[j] = x[j] * scale * weight[j]
```

需要处理每行的平方和归约。可以让一个线程块处理一个 token，使用共享内存或 warp reduction。

### TASK 2：causal mask + softmax

接口：`student_causal_softmax`

输入逻辑形状为 `[num_heads, tokens, tokens]`。对于第 `row` 行：

- `col > row` 的位置设置为 `-65504`。
- 对整行做数值稳定的 softmax。
- 先减去行最大值，再求指数和。

可以将 mask 和 softmax 融合到同一个 kernel 中，避免中间结果往返显存。

### TASK 3：Q/K/V projection

接口：`student_qkv_projection`

执行三个线性投影：

```text
Q = Wq^T * input
K = Wk^T * input
V = Wv^T * input
```

工程使用 column-major BLAS 约定。`embed_dim` 为 2048，`kv_dim` 为 512。可使用 `hipblasGemmEx`，注意 `HIPBLAS_OP_T`、`lda`、`ldb` 和输出 leading dimension。

### TASK 4：prefill QK

接口：`student_prefill_qk`

对一个 attention head 计算：

```text
scores = alpha * K^T * Q + beta * scores
```

head dimension 为 64，`prompt_len` 是 token 数。该接口返回 `hipblasStatus_t`，失败时应返回正确的 HIPBLAS 状态。

### TASK 5：prefill AV

接口：`student_prefill_av`

对一个 attention head 计算：

```text
output = alpha * V * scores + beta * output
```

矩阵的列主序布局和 leading dimension 必须与 TASK 4 及 `main.cpp` 中的调用保持一致。

### TASK 6：MLP projection

接口：`student_mlp_projection`

依次执行：

```text
gate = gate_w^T * input
up   = up_w^T * input
gate = SiLU(gate) * up
down = down_w^T * gate
```

可以使用 HIPBLAS 完成三个矩阵乘法，并使用 TASK 0 的 kernel 完成 SiLU gate。避免在 gate、up 和 down 之间发生不必要的设备到主机复制。

### TASK 7：Embedding Gather

接口：

- `student_embedding_gather`
- `student_embedding_gather_decode`

根据 token ID 从 embedding table 中取出对应向量：

```text
output[t] = embedding_table[token_ids[t]]
```

两个接口的核心计算相同：

- `student_embedding_gather` 用于 prefill，一次处理 prompt 中的多个 token。
- `student_embedding_gather_decode` 用于 decode，一次处理当前 batch 中各序列的最新 token。

Embedding 向量维度为 2048。可以让每个线程负责一个向量元素，并根据 token ID 做合并访问或向量化加载。

### TASK 8：RoPE

接口：

- `student_rope`
- `student_rope_decode`

RoPE 对每个 attention head 的 64 维向量按二维坐标旋转。对第 `p` 个维度对：

```text
x' = x * cos(angle) - y * sin(angle)
y' = x * sin(angle) + y * cos(angle)
```

prefill 接口处理多个 token，位置从 0 递增；decode 接口处理一个 token，使用传入的 `position`。频率表由 `init_rope_frequencies` 按模型配置初始化，不能自行改变位置定义。

### TASK 9：Residual Add

接口：`student_residual_add`

逐元素执行：

```text
hidden[i] = hidden[i] + residual[i]
```

矩阵大小为 `tokens * 2048`，适合使用一维逐元素 kernel。

### TASK 10：Paged Attention

接口：`student_paged_attention`

这是 decode 阶段对分页 KV cache 做 attention 的任务。工程中的关键参数为：

```text
Q heads        = 32
KV heads       = 8
GQA ratio      = 4
head dimension = 64
KV dimension   = 512
page size      = 16 tokens
```

`block_table_gpu` 将逻辑 page 映射到物理 page。每个物理 page 先存 K，再存 V：

```text
K offset = physical_block * BLOCK_BYTES
V offset = K offset + V_OFFSET
```

实现需要根据 `layer`、`gpu_active_slots`、`gpu_seq_lens` 和 `block_table_gpu` 找到正确的 KV 数据，并计算 scaled dot-product attention。可以使用在线 softmax，避免保存完整的 score 矩阵。

FlashAttention 风格的分块或融合实现属于 TASK 10 的高阶优化。它与基础实现使用同一个任务和同一套正确性、性能评价，不单独拆分分数。

## 5. CPU 参考代码的用法

先阅读 `src/optimization_cpu.cpp`，再修改 `src/optimization.cu`。CPU 参考代码展示：

- 每个接口的计算公式。
- bfloat16 的存储方式。
- 矩阵的 column-major 约定。
- token、head、page 和 layer 的索引方式。
- 输入输出缓冲区的大小。

`src/kernels_cpu.cpp` 和 `src/kernels.cu` 是通用后端实现，主要用于帮助理解已有的模型流程和 KV cache 布局。学生提交内容只应放在 `optimization.cu`。

## 6. CPU 版本编译和运行

CPU 版本用于理解流程和验证参考结果，不需要 DCU。需要 CMake、C++17 编译器和 BLAS。

```sh
cmake -S . -B build-cpu -DQDU_CPU=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j
```

运行不需要模型权重的逐任务测试：

```sh
./build-cpu/optimization-correctness
```

运行 CPU smoke：

```sh
./build-cpu/qdu-vllm-cpu --mode smoke
```

CPU smoke 需要当前工程目录中有 `model.safetensors`，并且会明显慢于 DCU。CPU 版本适合验证输出和调用流程，不适合最终性能测试。

CPU 版本也支持分别运行 Prefill、Decode 和完整 benchmark。请在工程根目录执行，确保 `model.safetensors` 与 `bench_prompts.json` 在当前目录：

```sh
./build-cpu/qdu-vllm-cpu --mode prefill
./build-cpu/qdu-vllm-cpu --mode decode
./build-cpu/qdu-vllm-cpu --mode all
```

`--mode all` 会在同一进程中运行 Prefill、Decode 并输出完整评分。CPU fallback 速度很慢，完整 benchmark 可能运行较长时间；CPU 结果用于验证流程和参考正确性，不作为 DCU 性能成绩。

清理 CPU 构建产物：

```sh
make -C build-cpu clean
```

如果需要删除 CPU 构建目录并重新配置：

```sh
rm -rf build-cpu
cmake -S . -B build-cpu -DQDU_CPU=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j
```

## 7. DCU 版本编译和运行

DCU 版本需要 DTK、HIP、HIPBLAS、CMake、C++17 编译器和 BLAS。远端 DTK 环境中，先设置：

```sh
export ROCM_PATH=/opt/dtk-26.04
export CPLUS_INCLUDE_PATH=/opt/dtk-26.04/include:$CPLUS_INCLUDE_PATH
```

配置并编译：

```sh
cmake -S . -B build-dcu -DUSE_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-dcu -j
```

运行前加载动态库：

```sh
export LD_LIBRARY_PATH=/opt/dtk-26.04/lib:/opt/dtk-26.04/lib64:/opt/dtk-26.04/dcc/lib:/opt/rocm/lib:$LD_LIBRARY_PATH
```

## 8. 正确性检查

先运行独立的逐任务测试：

```sh
./build-dcu/optimization-correctness
```

该程序会用小规模输入分别检查 TASK 0–10，不加载完整模型。输出中每一项都应出现 `PASS`。TASK 3、7、8 会分别检查多个相关接口，因此输出行数会多于任务数。

然后运行 smoke：

```sh
./build-dcu/qdu-vllm --mode smoke
```

smoke 会先执行同一套 correctness 检查，全部通过后加载模型，执行一个 16 层、31-token 的短推理。只有出现以下两部分才算完整通过：

```text
PASS TASK ...
Smoke inference completed ...
```

如果 correctness 失败，应先修复数值或布局问题，再进行性能测试。不要用放宽容差、跳过测试或修改测试代码的方式处理失败。

## 9. 完整性能测试

正确性通过后运行：

```sh
./build-dcu/qdu-vllm --mode prefill
./build-dcu/qdu-vllm --mode decode
./build-dcu/qdu-vllm --mode all
```

推荐评测使用 `--mode all`，它会先运行 correctness，再在同一个进程中依次运行 Prefill 和 Decode，避免跨进程保存旧分数。单独运行 `prefill` 或 `decode` 适合调试和定位性能问题。

性能测试覆盖模型的完整层数和 benchmark 场景。Prefill 使用 256、1024、3900 token 三个长度，每个计时点运行 1 次；Decode 测试 batch=1 和 batch=8 两个场景，每个场景生成 100 步。主要观察：

- **TTFT**：Time To First Token，首 token 延迟，主要反映 prefill。
- **TPOT**：Time Per Output Token，生成阶段每个输出 token 的平均时间，主要反映 decode。
- **端到端时间**：从请求开始到生成结束的总耗时。

### 评分方式

正确性检查是通过门槛，不单独计分；任何 correctness 项失败都不能进入有效排名。

- **Prefill：60 分**。使用 batch=1 的 256、1024、3900 token 场景，按 30%、35%、35% 加权 PFthru（token/s），以加权 30000 token/s 为满分基准。
- **Decode：20 分**。固定 256 token prompt，只测试 batch=1 和 batch=8，各生成 100 步。两个场景的吞吐量等权平均后计分；平均吞吐达到 500 token/s 得满分。
- **端到端：20 分**。使用 256 token Prefill 的 TTFT 加 batch=1 的 100-step Decode 总时间，计算 356 token 的端到端吞吐；500 token/s 为满分基准。

每项分数都封顶于该项满分，最终分数为三项之和，共 100 分。FlashAttention 属于可选高阶优化，和其他实现一起通过同一套 correctness 与性能评分，不单独拆分分数。

每次比较前应使用相同的构建类型、模型权重、输入场景和 warmup 流程。修改后先运行 correctness，再运行 smoke，最后记录 `--mode all` 的完整结果。

清理 DCU 构建产物：

```sh
make -C build-dcu clean
```

如果需要删除 DCU 构建目录并重新配置：

```sh
rm -rf build-dcu
cmake -S . -B build-dcu -DUSE_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-dcu -j
```

以上命令只清理和重建 DCU 构建目录，不会删除模型权重或源代码。

## 10. 推荐工作顺序

1. 编译 CPU 版本，运行 `optimization-correctness`，熟悉输出格式。
2. 阅读 `optimization_cpu.cpp` 和 `optimization.cuh`，确认一个任务的维度与布局。
3. 先移植 TASK 0（SiLU）、TASK 1（RMSNorm）、TASK 2（causal mask + softmax）、TASK 7（embedding）、TASK 8（RoPE）和 TASK 9（residual add），练习逐元素、归约和 gather kernel。
4. 每完成一项就运行对应 correctness；基础 kernel 移植完成后，再运行完整 correctness 和 `--mode smoke`。
5. 针对长 prompt Prefill 优化 TASK 4、5（QK、AV），并比较 TTFT 的变化。
6. 将 TASK 3（Q/K/V projection）和 TASK 6（MLP projection）中的矩阵乘移植到 HIPBLAS。两项在 Prefill 和 Decode 中都会反复执行，适合在基础 kernel 正确后作为整体性能提升阶段。
7. 最后移植 TASK 10（Paged attention），重点比较 Decode 的 TPOT 和吞吐变化。
8. 记录修改前后的 TTFT、TPOT 和端到端时间，再尝试 kernel 融合、访存优化、HIPBLAS 参数调整或 FlashAttention 等进阶优化。

每次只改变一个主要因素，便于定位错误和比较性能。TASK 0（SiLU）、TASK 2（causal mask + softmax）、TASK 7（embedding）、TASK 8（RoPE）和 TASK 9（residual add）适合练习逐元素、归约和 gather kernel，建议在开始矩阵乘移植前完成。

## 11. 常见问题

### CMake 找不到 HIP 或出现 `/hip/lib` 路径

确认已经设置：

```sh
export ROCM_PATH=/opt/dtk-26.04
export CPLUS_INCLUDE_PATH=/opt/dtk-26.04/include:$CPLUS_INCLUDE_PATH
```

删除旧的 `build-dcu` 后重新配置：

```sh
rm -rf build-dcu
cmake -S . -B build-dcu -DUSE_HIP=ON -DCMAKE_BUILD_TYPE=Release
```

### 程序提示找不到 `model.safetensors`

确认模型文件位于工程根目录：

```text
qdu-vllm/
  model.safetensors
  src/
  CMakeLists.txt
```

### correctness 通过但 smoke 失败

这通常说明完整流程中的维度、batch、KV cache 或 page table 处理与小测试不一致。检查 `main.cpp` 的调用参数和 `kernels.cu` 的布局说明，尤其是 TASK 8 的位置参数和 TASK 10 的 page 映射。

### 性能没有提升

确认提交的路径确实使用了新构建的 binary，并且没有继续调用 host fallback。检查是否存在 `hipMemcpyDeviceToHost` / `hipMemcpyHostToDevice`，以及是否在每个 token 或每一层中反复分配显存。

### 是否必须自己写所有 kernel

不必须。矩阵乘可以使用 HIPBLAS；逐元素、归约、mask、RoPE、residual 和分页 attention 更适合使用 HIP kernel。TASK 10 可以进一步实现 FlashAttention 风格的分块算法。

## 12. 提交内容

提交：

```text
src/optimization.cu
```

每队由队长统一提交本队成果。请队长在 **2026 年 12 月 3 日前**，将以下材料通过邮件发送至 **chucklee@qdu.edu.cn**：

- 本队最终的 `optimization.cu` 文件。
- 本队答辩 PPT。

不要提交本地 `build-cpu/`、`build-dcu/`、模型权重、临时日志或其他代码文件。提交前至少确认：

```sh
./build-dcu/optimization-correctness
./build-dcu/qdu-vllm --mode smoke
```

并记录 `--mode prefill` 和 `--mode decode` 的性能结果。评测端会用固定的工程其余部分重新编译和运行你的 `optimization.cu`。
