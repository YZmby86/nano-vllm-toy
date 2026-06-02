# Nano-vLLM 架构设计文档

## 1. 项目概览

Nano-vLLM 是一个从零构建的轻量级 vLLM 实现，整个推理引擎仅用约 1,500 行 Python 代码完成。项目目标是提供一个可读性高、功能完整的 LLM 离线推理引擎，同时保持与 vLLM 相当的推理性能。

### 核心特性

- **连续批处理（Continuous Batching）**：动态调度请求，最大化 GPU 利用率
- **分块预填充（Chunked Prefill）**：长 prompt 拆分为多个 step 执行，改善首 token 延迟
- **分页注意力（Paged Attention）**：KV Cache 按块分配，避免内存碎片
- **前缀缓存（Prefix Caching）**：基于 xxhash 的块级去重，跳过重复前缀计算
- **张量并行（Tensor Parallelism）**：支持 1-8 GPU 的模型分片
- **CUDA Graph**：Decode 阶段预捕获计算图，消除内核启动开销
- **torch.compile**：关键算子编译优化
- **KV Cache 量化**：支持 INT8、FP8 E4M3、FP8 E5M2 三种量化格式

### 技术栈

| 组件 | 用途 |
|------|------|
| PyTorch (>=2.4.0) | 模型推理、张量操作 |
| Triton (>=3.0.0) | KV Cache 读写的自定义 GPU 核函数 |
| FlashAttention | 高效注意力计算 |
| transformers (>=4.51.0) | 模型配置加载、分词器 |
| xxhash | 前缀缓存的哈希计算 |

---

## 2. 系统架构总览

### 分层架构

```
┌─────────────────────────────────────────────────────────┐
│                    用户应用层                              │
│         LLM.generate(prompts, sampling_params)           │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                   公共 API 层                             │
│    LLM  ←继承→  LLMEngine                                │
│    SamplingParams  /  Config                             │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                    引擎层（Engine）                        │
│                                                          │
│  ┌──────────┐  ┌─────────────┐  ┌──────────────────┐   │
│  │ Scheduler │  │ BlockManager│  │   ModelRunner     │   │
│  │  调度器    │  │  块管理器    │  │   模型执行器       │   │
│  └─────┬────┘  └──────┬──────┘  └────────┬─────────┘   │
│        │              │                   │              │
│        └──────────────┼───────────────────┘              │
│                       │                                  │
│                ┌──────▼──────┐                           │
│                │  Sequence   │                           │
│                │  序列管理    │                           │
│                └─────────────┘                           │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                    模型层（Models）                        │
│           Qwen3ForCausalLM                               │
│    Qwen3Model → Qwen3DecoderLayer × N                    │
│                   ├── Qwen3Attention                      │
│                   └── Qwen3MLP                           │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                    层实现（Layers）                        │
│  Attention │ kv_quant │ Linear │ RMSNorm │ RoPE         │
│  Sampler   │ SiluAndMul │ Embedding │ LMHead            │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                    工具层（Utils）                         │
│         Context（全局上下文）  /  loader（权重加载）         │
└─────────────────────────────────────────────────────────┘
```

### 数据流

一次完整的推理调用流程如下：

```
用户调用 LLM.generate(prompts, sampling_params)
    │
    ▼
LLMEngine.generate()
    │
    ├─► add_request(): 分词 → 创建 Sequence → 加入 Scheduler.waiting
    │
    └─► 循环调用 step() 直到所有请求完成
            │
            ▼
        Scheduler.schedule()
            ├─ Prefill: 从 waiting 取出序列 → can_allocate 检查 → 按 num_scheduled_tokens 部分调度
            │            （长 prompt 拆多次，未完成时仍留在 waiting 队列）
            └─ Decode:  从 running 取出序列 → 检查块空间 → 简单 pop 抢占
            │
            ▼
        ModelRunner.run(seqs, is_prefill)
            ├─ prepare_prefill() / prepare_decode(): 构建输入张量
            ├─ run_model(): 执行模型（eager 或 CUDA Graph 回放）
            └─ Sampler: 从 logits 采样得到 token_id
            │
            ▼
        Scheduler.postprocess(seqs, token_ids, is_prefill)
            ├─ hash_blocks(): 计算已调度块的 xxhash
            ├─ 推进 num_cached_tokens + 清空 num_scheduled_tokens
            ├─ prefill 未完成则跳过 append_token（继续等待下次调度）
            ├─ 追加生成的 token（prefill 完成或 decode）
            ├─ 检查 EOS / max_tokens 终止条件
            └─ 释放已完成序列的 KV Cache 块
```

---

## 3. 核心组件详解

### 3.1 公共 API 层

#### LLM 类

**文件**：[nanovllm/llm.py](../nanovllm/llm.py)

`LLM` 是 `LLMEngine` 的空子类（`class LLM(LLMEngine): pass`），作为面向用户的入口。所有实际逻辑都在 `LLMEngine` 中实现。

#### SamplingParams

**文件**：[nanovllm/sampling_params.py](../nanovllm/sampling_params.py)

采样参数数据类，包含三个字段：

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `temperature` | float | 1.0 | 采样温度，必须 > 1e-10（不允许贪心采样） |
| `max_tokens` | int | 64 | 最大生成 token 数 |
| `ignore_eos` | bool | False | 是否忽略 EOS token（用于基准测试） |

采样使用 Gumbel-max 技巧：将 logits 除以 temperature，加上指数分布噪声后取 argmax，避免显式多项式采样。

#### Config

**文件**：[nanovllm/config.py](../nanovllm/config.py)

引擎配置数据类，在 `__post_init__` 中自动加载 HuggingFace 模型配置并验证参数。

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model` | str | (必填) | 本地 HuggingFace 模型目录路径 |
| `max_num_batched_tokens` | int | 16384 | 单批次最大 token 数 |
| `max_num_seqs` | int | 512 | 最大并发序列数 |
| `max_model_len` | int | 4096 | 最大序列长度（受模型限制） |
| `gpu_memory_utilization` | float | 0.9 | KV Cache 可用 GPU 内存比例 |
| `tensor_parallel_size` | int | 1 | 张量并行 GPU 数量（1-8） |
| `enforce_eager` | bool | False | 禁用 CUDA Graph |
| `kv_quant` | bool/str | False | KV Cache 量化格式：`True`(INT8)、`"int8"`、`"fp8_e4m3"`、`"fp8_e5m2"` |
| `kvcache_block_size` | int | 256 | 每个 KV Cache 块的 token 数（必须是 256 的倍数） |
| `num_kvcache_blocks` | int | -1 | 运行时自动计算的缓存块总数 |

---

### 3.2 引擎层（Engine）

#### LLMEngine 编排器

**文件**：[nanovllm/engine/llm_engine.py](../nanovllm/engine/llm_engine.py)

引擎核心，负责协调所有组件。初始化流程：

1. 创建 `Config` 配置对象
2. 设置 `Sequence.block_size = config.kvcache_block_size`（类变量，统一各序列的块大小）
3. 为每个 TP worker 创建子进程（`torch.multiprocessing.spawn`）
4. 在 rank 0 创建 `ModelRunner`（加载模型、分配 KV Cache、捕获 CUDA Graph）
5. 加载分词器，设置 EOS token
6. 创建 `Scheduler`

核心方法：

- **`add_request(prompt, sampling_params)`**：将字符串或 token ID 列表包装为 `Sequence`，加入调度器
- **`step()`**：一次调度步骤 — `schedule()` → `model_runner.run()` → `postprocess()`
- **`generate(prompts, sampling_params, batch_size)`**：高层批量生成接口，实现连续批处理

#### Scheduler 调度器

**文件**：[nanovllm/engine/scheduler.py](../nanovllm/engine/scheduler.py)

维护两个双端队列：`waiting`（待处理）和 `running`（解码中）。

**`schedule()` 方法 — 两阶段调度：**

**阶段一：Prefill（预填充）**

采用 **Chunked Prefill** 策略，从 `waiting` 队列头部取出序列，检查：
- 当前已调度序列数 < `max_num_seqs`
- 批次 token 预算有剩余（`max_num_batched_tokens - num_batched_tokens > 0`）
- `block_manager.can_allocate(seq)` — 返回可缓存的块数（-1 表示空间不足）

满足条件时，计算本次可调度的 token 数（取序列剩余 token 和批次剩余预算的较小值），设置 `seq.num_scheduled_tokens`。如果 `num_cached_tokens + num_scheduled_tokens == num_tokens`，序列预填充完成，移入 `running`；否则留在 `waiting`，下次继续调度剩余部分。这允许长 prompt 在多个 step 中渐进完成。

**阶段二：Decode（解码）**

如果没有序列需要 prefill，则调度所有 `running` 序列进行解码。对每个序列检查 `block_manager.can_append(seq)` — 仅在当前块溢出时需要新块。如果空间不足，触发抢占：简单弹出 `running` 队列的最后一个序列（`self.running.pop()`），释放其 KV Cache 块，放回 `waiting` 队列头部。

**`postprocess()` 方法（3 参数）：**

```python
def postprocess(self, seqs, token_ids, is_prefill):
```

1. **哈希计算**：调用 `block_manager.hash_blocks(seq)` 计算本次调度块的 xxhash
2. **状态推进**：`num_cached_tokens += num_scheduled_tokens`，`num_scheduled_tokens = 0`
3. **prefill 未完成**：跳过 `append_token`，序列停留在 `waiting` 等待下次调度
4. **prefill 完成或 decode**：`append_token(token_id)`，检查 EOS/max_tokens，完成后释放资源

#### Sequence 序列

**文件**：[nanovllm/engine/sequence.py](../nanovllm/engine/sequence.py)

每个请求对应一个 `Sequence` 对象，跟踪完整的生命周期：

| 属性 | 说明 |
|------|------|
| `seq_id` | 自增 ID |
| `status` | WAITING / RUNNING / FINISHED |
| `token_ids` | 完整 token 列表（prompt + 生成） |
| `block_table` | KV Cache 块 ID 列表 |
| `num_cached_tokens` | 前缀缓存命中的 token 数 |
| `num_scheduled_tokens` | 当前 step 已调度的 token 数（Chunked Prefill） |
| `is_prefill` | 当前是否处于 prefill 阶段 |
| `temperature` / `max_tokens` / `ignore_eos` | 采样参数 |

- `first_token` 属性：返回 `num_prompt_tokens`，即首个生成 token 的位置

实现了自定义的 `__getstate__`/`__setstate__` 方法，用于跨进程的高效 pickle 序列化。prefill 阶段传输完整 `token_ids`，decode 阶段仅传输 `last_token`（通过 `is_prefill` 标志判定），大幅减少 IPC 开销。

#### BlockManager 块管理器

**文件**：[nanovllm/engine/block_manager.py](../nanovllm/engine/block_manager.py)

实现分页 KV Cache 管理，维护固定数量的 `Block` 对象池。

每个 `Block` 包含：
- `block_id`：块编号
- `ref_count`：引用计数（支持多序列共享）
- `hash`：xxhash 哈希值（用于前缀缓存）
- `token_ids`：块内 token 列表

**前缀缓存机制：**

分配块时，使用 xxhash 计算每个块的 token 哈希（链式：前一个块的哈希作为当前块的前缀）。如果哈希匹配且 token 内容一致，则复用已有块（`ref_count += 1`），并增加 `seq.num_cached_tokens`。这使得共享前缀的序列可以跳过重复的 prefill 计算。

核心操作：

| 方法 | 说明 |
|------|------|
| `can_allocate(seq)` | 返回可缓存的块数 `int`（-1 表示空间不足），同时检查空闲块数 |
| `allocate(seq, num_cached_blocks)` | 为序列分配所有块，前 `num_cached_blocks` 个尝试复用缓存 |
| `deallocate(seq)` | 递减引用计数，释放归零的块 |
| `can_append(seq)` | 检查是否需要新块（仅当 `len(seq) % block_size == 1`） |
| `may_append(seq)` | 溢出时分配新块 |
| `hash_blocks(seq)` | 在 postprocess 中独立调用，计算本次调度块的 xxhash（链式） |

#### ModelRunner 模型执行器

**文件**：[nanovllm/engine/model_runner.py](../nanovllm/engine/model_runner.py)

负责所有 GPU 端操作。初始化流程：

1. 初始化 `torch.distributed`（NCCL 后端）
2. 实例化 `Qwen3ForCausalLM` 并加载 SafeTensors 权重
3. 执行 warmup（最大批次），稳定 CUDA 内存
4. 分配 KV Cache（单一连续张量）
5. 可选：捕获 CUDA Graph

**KV Cache 分配：**

分配为单一连续张量，形状为 `[2, num_layers, num_blocks, block_size, num_kv_heads * head_dim]`。通过 warmup 后的空闲 GPU 内存计算 `num_kvcache_blocks`。对量化缓存，额外分配 FP32 scale 张量。

**CUDA Graph 捕获（`capture_cudagraph`）：**

为 decode 阶段预捕获计算图，批次大小为 `[1, 2, 4, 8, 16, 32, ..., 512]`（幂次递增）。使用共享内存池避免重复分配。仅用于 decode（prefill 形状不固定，无法复用）。

**张量并行 IPC：**

多 GPU 时，rank 0 通过 `SharedMemory` 写入 pickle 序列化的方法调用，worker rank 通过 `Event` 信号读取并执行。这是一种轻量级 RPC 机制，避免了 `torch.distributed` 处理控制消息的开销。

**`run()` 方法：**

1. `prepare_prefill()` 或 `prepare_decode()` — 构建输入张量，设置全局 Context
2. `run_model()` — 执行模型（eager 或 CUDA Graph 回放）
3. `Sampler` 从 logits 采样得到 token ID
4. `reset_context()` 清除全局上下文

---

### 3.3 模型层（Models）

#### Qwen3ForCausalLM

**文件**：[nanovllm/models/qwen3.py](../nanovllm/models/qwen3.py)

完整的 Qwen3 模型实现，采用标准 Transformer 解码器架构：

```
Qwen3ForCausalLM
  ├── Qwen3Model
  │     ├── VocabParallelEmbedding      # 词表并行嵌入
  │     ├── N × Qwen3DecoderLayer
  │     │     ├── RMSNorm               # 输入归一化
  │     │     ├── Qwen3Attention
  │     │     │     ├── QKVParallelLinear    # 融合 Q/K/V 投影
  │     │     │     ├── QKV RMSNorm         # Qwen3 特有的 q_norm / k_norm（仅 qkv_bias=False 时）
  │     │     │     ├── RotaryEmbedding     # RoPE 位置编码，支持 rope_scaling 动态配置
  │     │     │     ├── Attention           # FlashAttention + KV Cache（支持量化）
  │     │     │     └── RowParallelLinear   # 输出投影
  │     │     ├── RMSNorm               # 后注意力归一化
  │     │     └── Qwen3MLP
  │     │           ├── MergedColumnParallelLinear  # gate + up 融合投影
  │     │           ├── SiluAndMul                  # SwiGLU 激活
  │     │           └── RowParallelLinear           # down 投影
  │     └── RMSNorm                     # 最终归一化
  └── ParallelLMHead                    # LM Head（复用 embedding 权重）
```

`rope_scaling` 通过 `getattr(config, "rope_scaling", None)` 动态从 HuggingFace 配置读取，支持 Qwen3 自定义 RoPE 扩展策略。`rope_theta` 在 `rope_scaling` 为 dict 时优先从其 `"rope_theta"` 键中获取。

**packed_modules_mapping**：定义 HuggingFace 权重名到融合模块的映射：
- `q_proj` + `k_proj` + `v_proj` → `qkv_proj`（QKV 融合投影）
- `gate_proj` + `up_proj` → `gate_up_proj`（门控融合投影）

支持 `tie_word_embeddings`（embedding 与 LM Head 共享权重）。

---

### 3.4 层实现（Layers）

#### Attention

**文件**：[nanovllm/layers/attention.py](../nanovllm/layers/attention.py)

注意力层使用 FlashAttention 实现高效计算，并通过自定义 Triton 核函数管理 KV Cache。

| 阶段 | 实现 |
|------|------|
| Prefill | `flash_attn_varlen_func` — 变长 FlashAttention，支持因果掩码和 block_table（前缀缓存） |
| Decode | `flash_attn_with_kvcache` — 分页 KV Cache 注意力 |

**KV Cache 写入**：自定义 Triton 核函数 `store_kvcache_kernel` 根据 `slot_mapping` 将 K/V 向量写入分页缓存。量化模式下，写入时量化，读取时惰性反量化。

#### KV Cache 量化

**文件**：[nanovllm/layers/kv_quant.py](../nanovllm/layers/kv_quant.py)

支持三种量化格式：INT8、FP8 E4M3、FP8 E5M2。

**设计思路**：
- **量化时机**：写入 KV Cache 时（`store`）
- **反量化时机**：注意力计算时（`dequant`）
- **量化粒度**：逐 token、逐 head 的对称量化
- **Scale**：`max(|x|) / 127`，FP32 存储，每个 (token, head) 一个 scale

Triton 核函数：

| 核函数 | 功能 |
|--------|------|
| `store_kvcache_int8_kernel` | INT8 量化写入 |
| `store_kvcache_fp8_e4m3_kernel` | FP8 E4M3 量化写入 |
| `store_kvcache_fp8_e5m2_kernel` | FP8 E5M2 量化写入 |
| `dequant_kvcache_kernel` | INT8 反量化 |
| `dequant_kvcache_fp8_e4m3_kernel` | FP8 E4M3 反量化 |
| `dequant_kvcache_fp8_e5m2_kernel` | FP8 E5M2 反量化 |

内存节省：量化后每个元素 1 字节 + scale 4 字节/token/head，相比 BF16 的 2 字节/元素，约减少 50% KV Cache 内存。

#### 线性层

**文件**：[nanovllm/layers/linear.py](../nanovllm/layers/linear.py)

所有线性层支持张量并行，通过 `weight_loader` 属性处理分片加载：

| 类 | 分片方式 | 用途 |
|----|----------|------|
| `ReplicatedLinear` | 无分片 | 标准线性层 |
| `ColumnParallelLinear` | 输出维度分片 | 按列切分权重 |
| `MergedColumnParallelLinear` | 输出维度分片（多投影融合） | gate + up 融合 |
| `QKVParallelLinear` | 输出维度分片（Q/K/V 融合） | QKV 投影 |
| `RowParallelLinear` | 输入维度分片 + all_reduce；支持 `bias` 参数（ndim==1 走独立分支） | 输出投影 |

#### 其他层

| 文件 | 类 | 优化方式 | 说明 |
|------|-----|----------|------|
| [layernorm.py](../nanovllm/layers/layernorm.py) | `RMSNorm` | `@torch.compile` | 融合残差加法 + 归一化路径 |
| [rotary_embedding.py](../nanovllm/layers/rotary_embedding.py) | `RotaryEmbedding` | `@torch.compile` | RoPE，预计算 cos/sin 缓存 |
| [sampler.py](../nanovllm/layers/sampler.py) | `Sampler` | `@torch.compile` | Gumbel-max 采样 |
| [activation.py](../nanovllm/layers/activation.py) | `SiluAndMul` | `@torch.compile` | SwiGLU 激活函数 |
| [embed_head.py](../nanovllm/layers/embed_head.py) | `VocabParallelEmbedding` / `ParallelLMHead` | TP 分片 | 词表并行嵌入和 LM Head |

---

### 3.5 工具层（Utils）

#### Context 全局上下文

**文件**：[nanovllm/utils/context.py](../nanovllm/utils/context.py)

全局 `Context` 数据类，在每次模型前向传播前设置，传播后清除。携带注意力层所需的元数据：

| 字段 | 说明 |
|------|------|
| `is_prefill` | 是否为 prefill 阶段 |
| `cu_seqlens_q` / `cu_seqlens_k` | 累积序列长度（FlashAttention varlen API） |
| `max_seqlen_q` / `max_seqlen_k` | 最大序列长度 |
| `slot_mapping` | KV Cache 写入位置映射 |
| `context_lens` | 各序列的上下文长度 |
| `block_tables` | 各序列的块表 |

#### 权重加载器

**文件**：[nanovllm/utils/loader.py](../nanovllm/utils/loader.py)

遍历模型目录中的所有 `.safetensors` 文件，根据 `packed_modules_mapping` 将 HuggingFace 权重映射到融合参数。每个参数的 `weight_loader` 自动处理张量并行分片。

---

## 4. 关键设计决策

### 4.1 连续批处理与 Chunked Prefill

Nano-vLLM 的连续批处理实现在 `LLMEngine.generate()` 中：请求以 `batch_size` 为单位增量添加到调度器，而非一次性提交所有请求。每次 `step()` 调用中，调度器优先处理 prefill（新请求），然后处理 decode（已有请求），使得新旧请求可以交替执行。

**Chunked Prefill** 是对连续批处理的补充：长 prompt 的 prefill 阶段可以拆分为多个 step，每个 step 处理 `num_scheduled_tokens` 个 token，不超过批次 token 预算。未完成的 prefill 序列仍然留在 `waiting` 队列，下次 step 继续调度。这避免了单个长 prompt 阻塞整体调度，改善了系统延迟和吞吐。

### 4.2 分页注意力与前缀缓存

KV Cache 不使用连续内存，而是按固定大小的块（默认 256 token）分配。`BlockManager` 通过引用计数支持块共享。前缀缓存使用 xxhash 链式哈希：每个块的哈希包含前一个块的哈希作为前缀，使得共享相同前缀的序列可以复用已计算的 KV Cache，跳过重复 prefill。

### 4.3 CUDA Graph 仅用于 Decode

CUDA Graph 要求输入形状固定。Prefill 阶段的序列长度不一致，无法复用同一计算图；Decode 阶段每个序列只处理一个 token，批次大小固定，适合 CUDA Graph 加速。因此仅对 decode 阶段捕获图，预捕获批次大小为 `[1, 2, 4, 8, 16, 32, ..., 512]`。

### 4.4 torch.compile 应用策略

`@torch.compile` 仅应用于热路径算子（RMSNorm、RoPE、Sampler、SiluAndMul），而非整个模型。这些算子在每次推理中被大量调用，编译后的融合内核可以显著减少内核启动开销和内存带宽。

### 4.5 张量并行 IPC 机制

多 GPU 时，rank 0 通过 `SharedMemory`（1MB 固定大小）发送 pickle 序列化的方法调用，worker rank 通过 `multiprocessing.Event` 信号读取并执行。这比使用 `torch.distributed` 的点对点通信更轻量，适合控制面消息（方法名 + 参数）。数据面通信（如 `all_reduce`、`gather`）仍通过 NCCL 完成。

---

## 5. 性能优化技术汇总

| 优化技术 | 应用位置 | 效果 |
|----------|----------|------|
| **Chunked Prefill** | Scheduler | 拆分长 prompt，避免阻塞调度 |
| **CUDA Graph** | Decode 阶段 | 消除 CPU 内核启动开销 |
| **torch.compile** | RMSNorm、RoPE、Sampler、SiluAndMul | 算子融合，减少内存带宽 |
| **融合残差 RMSNorm** | `add_rms_forward` | 一次读写完成残差加法和归一化 |
| **Pinned Memory + 异步传输** | 所有 CPU→GPU 张量 | 重叠数据传输与计算 |
| **KV Cache 量化** | INT8/FP8 | ~50% KV Cache 内存节省 |
| **前缀缓存** | BlockManager | 跳过共享前缀的重复 prefill |
| **连续批处理** | Scheduler + generate() | 最大化 GPU 利用率 |
| **融合 QKV/Gate-Up 投影** | QKVParallelLinear, MergedColumnParallelLinear | 减少矩阵乘法次数 |
| **`rope_scaling` 动态配置** | Qwen3Attention | 支持 Qwen3 自定义 RoPE 扩展策略 |

---

## 6. 附录

### 文件结构速查表

```
nanovllm/
├── __init__.py                 # 公共 API: LLM, SamplingParams
├── llm.py                      # LLM 类（LLMEngine 子类）
├── config.py                   # Config 配置数据类
├── sampling_params.py          # SamplingParams 采样参数
├── engine/
│   ├── llm_engine.py           # LLMEngine: 编排器，连续批处理
│   ├── scheduler.py            # Scheduler: prefill/decode 调度，抢占
│   ├── sequence.py             # Sequence: 请求状态跟踪
│   ├── block_manager.py        # BlockManager: 分页 KV Cache + 前缀缓存
│   └── model_runner.py         # ModelRunner: 模型执行，CUDA Graph，TP IPC
├── models/
│   └── qwen3.py                # Qwen3ForCausalLM: 完整模型定义
├── layers/
│   ├── attention.py            # Attention: FlashAttention + Triton KV 写入
│   ├── kv_quant.py             # KV Cache 量化: INT8/FP8 Triton 核函数
│   ├── linear.py               # TP 线性层: Column, Row, QKV, Merged
│   ├── embed_head.py           # VocabParallelEmbedding, ParallelLMHead
│   ├── layernorm.py            # RMSNorm（融合残差路径）
│   ├── rotary_embedding.py     # RoPE 位置编码
│   ├── sampler.py              # Gumbel-max 采样器
│   └── activation.py           # SiluAndMul 激活
└── utils/
    ├── context.py              # 全局 Context 数据类
    └── loader.py               # SafeTensors 权重加载器
```

### 配置参数参考

| 参数 | 类型 | 默认值 | 范围/约束 | 说明 |
|------|------|--------|-----------|------|
| `model` | str | 必填 | 有效目录路径 | HuggingFace 模型路径 |
| `max_num_batched_tokens` | int | 16384 | >= max_model_len | 单批次最大 token 数 |
| `max_num_seqs` | int | 512 | 正整数 | 最大并发序列数 |
| `max_model_len` | int | 4096 | 受模型限制 | 最大序列长度 |
| `gpu_memory_utilization` | float | 0.9 | (0, 1] | GPU 内存使用比例 |
| `tensor_parallel_size` | int | 1 | 1-8 | 张量并行 GPU 数 |
| `enforce_eager` | bool | False | - | 禁用 CUDA Graph |
| `kv_quant` | bool/str | False | False/True/"int8"/"fp8_e4m3"/"fp8_e5m2" | KV Cache 量化格式 |
| `kvcache_block_size` | int | 256 | 256 的倍数 | KV Cache 块大小 |
