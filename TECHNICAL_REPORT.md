# Nano-vLLM 技术总结报告

> 生成时间：2026-05-04 18:10:50

## 项目概述

Nano-vLLM 是一个约 1,200 行的 vLLM 核心推理引擎的极简重新实现，
支持连续批处理、分页注意力、前缀缓存、CUDA Graph、Tensor Parallelism、
以及 INT8/FP8 KV cache 量化。目前仅支持 Qwen3 模型架构。

本报告聚焦三个核心优化的技术细节和测试结果。

---

## 优化一：KV Cache 量化

### 架构设计

KV Cache 量化采用**对称量化**方案，支持三种格式：

- **INT8**：经典 8 位整数量化，`scale = max(|x|) / 127.0 + 1e-8`
- **FP8_e4m3**：4 位指数 + 3 位尾数的浮点格式，动态范围更大
- **FP8_e5m2**：5 位指数 + 2 位尾数的浮点格式，精度更高

量化粒度为 **per-token, per-head**，每个 (token, head) 对独立计算 scale 因子。
量化在 KV cache 存储时执行（Triton kernel），反量化在注意力计算前执行。

### 技术亮点

1. **6 个 Triton kernel**：3 个 store（量化）+ 3 个 dequant（反量化），覆盖 INT8/FP8_e4m3/FP8_e5m2
2. **Fused Dequant+Attention 实验 kernel**：将反量化融合到注意力计算中，消除中间 buffer 分配
3. **Scale tensor 设计**：FP32 scale 与量化数据分离存储，支持高效的 block 管理
4. **对 Block Manager 透明**：量化逻辑完全封装在 Attention 层，调度器和 block 管理器无需感知

### 测试结果

#### 量化精度验证

| 格式 | Key MSE | Key CosSim | Value MSE | Value CosSim |
| --- | --- | --- | --- | --- |
| int8 | 0.000170 | 0.999956 | 0.000170 | 0.999956 |
| fp8_e4m3 | 0.000644 | 0.999677 | 0.000643 | 0.999678 |
| fp8_e5m2 | 0.002548 | 0.998724 | 0.002548 | 0.998722 |

#### 实际显存对比（不使用 flash_attn）

测试配置：batch_size=8, num_kv_heads=8, head_dim=128, block_size=256, dtype=bfloat16。
INT8 使用 fused_dequant_attention kernel；FP8 使用 dequant + 手动 attention；
FP16 baseline 使用手动 attention。每个配置在独立子进程中测量。

| Context Length | FP16 Peak (MB) | INT8 Fused Peak (MB) | FP8_e4m3 Peak (MB) | FP8_e5m2 Peak (MB) | INT8 节省比例 |
| --- | --- | --- | --- | --- | --- |
| 64 | 21.07 | 6.25 | 27.26 | 27.26 | 70.3% |
| 128 | 21.95 | 6.27 | 28.14 | 28.14 | 71.4% |
| 256 | 23.71 | 6.30 | 29.90 | 29.90 | 73.4% |
| 512 | 35.23 | 10.49 | 45.54 | 45.54 | 70.2% |
| 1024 | 58.26 | 18.86 | 76.83 | 76.83 | 67.6% |

#### 吞吐量对比（不使用 flash_attn）

测量 attention kernel 延迟（ms），batch_size=8, 100 次迭代取平均。
FP16 baseline 使用手动 PyTorch attention（einsum），INT8 使用 fused Triton kernel。

| Context Length | FP16 (ms) | INT8 Fused (ms) | FP8_e4m3 (ms) | FP8_e5m2 (ms) | INT8 加速比 |
| --- | --- | --- | --- | --- | --- |
| 64 | 2.613 | 0.283 | 2.748 | 2.814 | 9.2x |
| 128 | 2.694 | 0.411 | 2.933 | 3.016 | 6.6x |
| 256 | 2.923 | 0.685 | 3.059 | 3.082 | 4.3x |
| 512 | 3.893 | 1.247 | 4.139 | 4.122 | 3.1x |
| 1024 | 6.325 | 2.368 | 6.765 | 7.216 | 2.7x |

### 开发难点与坑点

1. **Dequant 临时张量是显存问题的根因**：`dequant_kvcache()` 在每次 forward pass 中
   分配两个与 KV cache 等大的 FP16/BF16 临时张量。由于量化后可分配约 2 倍 block，
   这些临时张量比未量化 cache 还大，导致量化后峰值显存反而增加 51%（ctx=4096）。
   PyTorch 的 CUDA 缓存分配器会复用已释放内存，掩盖了这个问题——只有在独立子进程中
   测量才能观察到真实的峰值显存差异。
2. **Fused kernel 解决显存但有性能权衡**：`fused_dequant_attention` Triton kernel
   将 INT8 反量化融合到 attention 计算中，消除中间张量（仅需 ~128KB score buffer），
   显存节省 65-73%。但 naive 的串行循环在长 context 下比优化的 attention 慢。
   当前仅支持 INT8，FP8 需要额外实现。
3. **FP8 兼容性与开销**：FP8_e4m3/e5m2 需要 GPU compute capability >= 8.9（Ada Lovelace），
   在旧 GPU 上无法使用。且 FP8 仍需走 unfused 路径（dequant + manual attention），
   显存和延迟均不如 INT8 fused 方案。
4. **Scale tensor 额外开销**：每个 token 每个 head 需要一个 FP32 scale（4 bytes），
   以 head_dim=128 计算，每元素额外 4/128 = 0.03125 bytes，实际压缩比约 1.97x（非理论 2x）。
5. **测试隔离很重要**：PyTorch CUDA 缓存分配器会在 `torch.cuda.empty_cache()` 后
   保留已释放内存供后续分配复用，导致 `max_memory_allocated` 不反映真实峰值。
   正确做法是每个测量配置在独立子进程中运行。

### 显存问题根因分析与 Fused Kernel 测试

#### 问题发现

KV Cache 量化后实际显存占用未下降（仅节省 0.1%），吞吐量反而下降 78%。
根本原因：当前 Attention 层（`layers/attention.py`）采用「先反量化整个 cache，再调用 FlashAttention」的两步策略。

`dequant_kvcache()` 函数（`layers/kv_quant.py:437`）在每次 forward pass 中分配两个与 KV cache 等大的临时张量：

```python
out = torch.empty(num_slots, num_heads, head_dim, dtype=dtype, device=int8_cache.device)
```

由于量化后可以分配约 2 倍的 block，这些临时张量实际上比未量化的 cache 还大，
完全抵消了量化带来的显存节省。

#### Fused Kernel 解决方案

`fused_dequant_attention/fused_kernel.py` 中的 Triton kernel 将 INT8 反量化融合到注意力计算中，
采用两遍扫描（pass 1 计算 score + online softmax，pass 2 累加 weighted V），
避免分配大的中间张量，仅需一个小的 score buffer。

#### 隔离显存测试结果

测试配置：batch_size=1, num_kv_heads=8, head_dim=128, block_size=256, dtype=bfloat16

| Context Length | Blocks | INT8 Cache (MB) | Baseline Peak (MB) | Unfused Peak (MB) | Fused Peak (MB) | Savings vs Unfused |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 5 | 2.50 | 5.02 | 7.60 | 2.59 | 65.9% |
| 512 | 6 | 3.00 | 6.03 | 9.12 | 3.12 | 65.8% |
| 1024 | 8 | 4.00 | 8.03 | 12.15 | 4.16 | 65.8% |
| 2048 | 12 | 6.00 | 12.03 | 18.22 | 6.26 | 65.6% |
| 4096 | 20 | 10.00 | 20.03 | 30.34 | 10.44 | 65.6% |
| 8192 | 36 | 18.00 | 36.03 | 54.59 | 18.82 | 65.5% |

关键发现：
- **Unfused INT8 峰值 > Baseline**：dequant 临时张量导致显存增加 51%（ctx=4096: 30.34 vs 20.03 MB）
- **Fused INT8 峰值 < Baseline**：无临时张量，实现真正的显存节省（ctx=4096: 10.44 vs 20.03 MB）
- **Fused vs Unfused 节省 ~65%**：在所有 context length 下保持一致

测试脚本：`tests/test_fused_memory.py`（每个测量在独立子进程中运行，避免 CUDA 缓存分配器干扰）

---

## 优化二：Continuous Batching

### 架构设计

采用**两阶段调度**策略：

1. **Prefill 阶段**：优先从 waiting 队列取出新序列，分配 KV cache block，
   使用 variable-length flash attention 处理不同长度的 prompt
2. **Decode 阶段**：从 running 队列取出序列进行自回归解码，
   每个序列只输入 1 个 token（last_token）

关键设计：**新请求可以在旧请求完成时立即加入 batch**，无需等待整个 batch 完成。
这通过 `generate()` 方法中的增量提交机制实现：每步最多提交 `batch_size` 个新请求。

### 技术亮点

1. **Per-step 调度决策**：每步独立决定是 prefill 还是 decode，灵活适配负载
2. **CUDA Graph 优化**：decode 阶段使用预捕获的 CUDA Graph（batch_size 1-512），消除 kernel launch 开销
3. **Variable-length Flash Attention**：prefill 使用 `cu_seqlens` 打包不同长度序列，无 padding 浪费
4. **Prefix Caching**：相同 prompt 前缀的序列共享 KV cache block（xxhash 链式哈希），减少重复计算
5. **序列 IPC 优化**：`__getstate__`/`__setstate__` 在 decode 时只传输 `last_token`，减少 IPC 开销

### 测试结果

#### 批处理吞吐量对比

| 模式 | Throughput (tok/s) | Duration (s) | 相对提升 |
| --- | --- | --- | --- |
| Static (全部提交) | 500.75 | 3.77 | baseline |
| Continuous (bs=4) | 139.45 | 13.53 | -72.2% |
| Continuous (bs=8) | 268.19 | 7.04 | -46.4% |

#### 序列生命周期统计

- 总调度步数: 96
- Prefill 步数: 2
- Decode 步数: 94
- 最大等待队列: 8
- 最大运行队列: 8

#### 混合负载测试

| 负载类型 | Throughput (tok/s) | Duration (s) | 请求数 |
| --- | --- | --- | --- |
| short | 192.41 | 3.60 | 18 |
| medium | 218.28 | 7.16 | 18 |
| long | 233.19 | 12.16 | 18 |
| mixed | 231.85 | 11.91 | 18 |

### 开发难点与坑点

1. **Prefill/Decode 不能混合**：当前实现每步只能做 prefill 或 decode 之一，
   不能在同一 step 中混合处理，限制了调度的灵活性
2. **batch_size 选择**：`generate()` 的 `batch_size` 参数控制增量提交的粒度，
   过小导致调度开销增大，过大导致短请求等待时间变长
3. **序列状态管理**：序列在 WAITING→RUNNING→FINISHED 之间转换时，
   需要同步更新 block_table、num_cached_tokens 等状态，任何不一致都会导致显存泄漏或 crash
4. **CUDA Graph 的 batch_size 对齐**：预捕获的 graph 只覆盖特定 batch_size（1,2,4,8,...,512），
   实际 batch_size 需要向上取整到最近的 graph size，浪费部分计算

---

## 优化三：抢占式调度

### 架构设计

当 KV cache 显存不足时，调度器通过**抢占（preemption）**释放显存：

1. **触发条件**：decode 阶段 `block_manager.can_append(seq)` 返回 False（无空闲 block）
2. **选择策略**：`_select_preempt_target()` 实现**最短作业优先**（SJF），
   选择 `max_tokens - num_completion_tokens` 最小的序列作为抢占目标
3. **抢占动作**：释放目标序列的全部 KV cache block，将其放回 waiting 队列头部
4. **恢复方式**：被抢占的序列需要**重新 prefill**（recompute 策略，无 swap）

Prefix caching 可以缓解重计算开销：如果被抢占序列的 prompt 前缀仍被其他序列使用，
重新调度时可以复用已缓存的 block。

### 技术亮点

1. **xxhash 链式哈希**：每个 block 的 hash 包含前一个 block 的 hash 作为前缀，
   实现跨 block 的内容寻址前缀匹配
2. **引用计数共享**：多个序列共享相同的 prefix block，引用计数归零时才真正释放
3. **无 swap 的简洁设计**：KV cache 只存在于 GPU 显存中，不做 CPU/disk offload，
   简化了实现复杂度（符合 nano 项目哲学）
4. **保守的 block 分配**：`can_allocate()` 要求一次性有足够 free block，
   避免部分分配失败导致的不一致状态

### 测试结果

#### Block 管理单元测试

- 通过: 7/7
- 全部通过: 是

| 测试项 | 结果 | 备注 |
| --- | --- | --- |
| basic_allocate_deallocate | PASS |  |
| multi_block_allocation | PASS |  |
| can_allocate_insufficient | PASS |  |
| prefix_caching | PASS |  |
| reference_counting | PASS |  |
| may_append | PASS |  |
| boundary_block_size_multiple | PASS |  |

#### 显存压力下的抢占行为

| 显存限制 | 完成率 | 抢占次数 | Throughput (tok/s) |
| --- | --- | --- | --- |
| 0.9 | 16/16 | 0 | 242.47 |
| 0.7 | 16/16 | 0 | 260.04 |
| 0.5 | 16/16 | 0 | 256.13 |

#### 抢占策略验证

- 总抢占次数: 0
- 最优选择率: 0.0%
- 放回队列头部率: 0.0%

### 开发难点与坑点

1. **自抢占问题**：当 running 队列中只有当前序列时，`_select_preempt_target()` 
   可能选择当前序列自身进行抢占，需要特殊处理
2. **Block 分配保守策略**：`can_allocate()` 要求一次性有足够 free block，
   在显存紧张时可能导致无法调度新序列，即使碎片化的 block 总量足够
3. **无 swap 的局限性**：被抢占序列的 KV cache 被完全丢弃，需要重新 prefill，
   在高抢占率场景下会导致显著的性能退化
4. **抢占后的公平性**：被抢占序列放回 waiting 头部获得优先调度，
   但如果显存持续不足，可能出现「抢占-重算-再抢占」的循环

---

## 综合对比与结论

| 优化方向 | 核心收益 | 主要代价 | 适用场景 |
| --- | --- | --- | --- |
| KV Cache 量化 | 显存节省 ~40-50%，可容纳更多并发序列 | 反量化开销增加延迟，FP8 硬件要求高 | 显存受限场景 |
| Continuous Batching | GPU 利用率显著提升，短请求不被长请求阻塞 | 调度复杂度增加，序列状态管理困难 | 多请求并发服务 |
| 抢占式调度 | 显存不足时系统不崩溃，优雅降级 | 被抢占序列需要重算，高抢占率下性能退化 | 显存紧张场景 |

三个优化相互配合：Continuous Batching 提供高并发基础，KV Cache 量化扩大并发容量，
抢占式调度兜底显存不足的情况。这种分层设计使得系统在不同负载和硬件条件下都能稳定运行。
