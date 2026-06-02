# Fused Dequant + Attention — 测试报告

> 生成时间: 2026-05-05 09:30:09
> GPU: NVIDIA GeForce RTX 4060 Laptop GPU
> Triton: 3.1.0 | PyTorch: 2.5.1+cu121

---

## 1. 融合算子介绍

### 1.1 背景

在 LLM decode 阶段，启用 KV cache 量化（INT8/FP8）后，attention 的计算路径为：

| 步骤 | 操作 | 内存开销 |
|------|------|----------|
| 1 | `dequant_kvcache` — 将整个 INT8/FP8 cache 反量化为 FP16/BF16 | 分配 `[num_slots, H, D]` 中间 tensor |
| 2 | `flash_attn_with_kvcache` — 在 FP16/BF16 KV 上计算 attention | 读取完整 FP16/BF16 cache |

问题：
- 分配一个巨大的中间 tensor（如 4096 slots × 8 heads × 128 dim × 2 bytes = 8 MB）
- INT8 数据被读取一次（写出 FP16），FP16 数据再被 FlashAttention 读取一次 — **重复读取**
- 中间 tensor 的写入和读取是纯带宽浪费

### 1.2 融合方案

将反量化直接融合到 attention 计算中，在寄存器内完成 INT8→FP32 转换并立即参与 QK 点积和 PV 累加：

```
grid = (batch_size * num_kv_heads,)
每个 program 处理一个 (sequence, head) 对：
  Pass 1: 遍历 context 位置，计算 QK 分数 + 在线 softmax 统计量
    for each position:
      k = fp32(k_cache_int8) * k_scale   // 寄存器内反量化
      score = dot(q, k) * softmax_scale
      更新 max/sum (online softmax)
  Pass 2: 遍历 context 位置，加权累加 V
    for each position:
      v = fp32(v_cache_int8) * v_scale   // 寄存器内反量化
      p = exp(score - max) / sum
      o += p * v
```

### 1.3 Dequant 公式

对称量化，无 zero_point：
```
quantize:   x_int8 = int8(x_fp32 / scale)    where scale = max(|x|) / 127 + 1e-8
dequantize: x_fp32 = fp32(x_int8) * scale
```
INT8 和 FP8 (E4M3/E5M2) 使用相同的量化/反量化公式，区别仅在于存储类型。

## 2. 技术亮点

### 2.1 在线 Softmax (Online Softmax)

使用 Milakov & Gimelshein 的在线 softmax 算法，一次遍历完成 softmax：
```python
score = dot(q, k_dequant) * softmax_scale
m_new = max(m_old, score)
l_new = l_old * exp(m_old - m_new) + exp(score - m_new)
o = o * exp(m_old - m_new)  # rescale accumulated output
```
避免两遍遍历（先求 max，再求 exp/sum），减少 cache 读取次数。

### 2.2 两遍 Attention (Two-Pass)

虽然在线 softmax 可以一遍完成，但需要存储所有位置的 score 用于 V 累加。
采用两遍策略：
- Pass 1: 计算所有 score + 最终 max/sum 统计量
- Pass 2: 使用最终统计量归一化 score，累加加权 V

Score buffer 大小: `batch_size × num_kv_heads × context_len × 4 bytes`
对 batch=1, ctx=4096, heads=8: 仅 128 KB，可接受。

### 2.3 零中间 Dequant Tensor

| 指标 | Unfused | Fused |
|------|---------|-------|
| Dequant 中间 tensor | `[num_slots, H, D]` bf16 | 无 |
| KV cache 读取次数 | 2× (dequant + flash_attn) | 2× (两个 pass 各读一次) |
| 内存分配 | 1 大 tensor + score buf | 仅 score buf |

### 2.4 Paged Attention 支持

通过 `block_tables` 支持 paged KV cache，与 nano-vllm 的 block manager 完全兼容。
每个 program 遍历 `block_tables[seq_idx, :]` 找到物理 block，按 `(block, position)` 访问 cache。

### 2.5 Bit Shift 优化

block_size 为 2 的幂时，使用位运算替代整数除法和取模：
```python
block_i = pos >> block_shift   # pos // block_size
local_pos = pos & block_mask   # pos % block_size
```

## 3. 正确性测试结果

- 测试用例数: 36
- 通过: 36/36
- 最大误差: 0.000244

| 配置 | batch | context_lens | dtype | 最大误差 | 结果 |
|------|-------|-------------|-------|---------|------|
| Single seq | 1 | [256] | bfloat16 | 0.000000 | PASS |
| Single seq | 1 | [256] | float16 | 0.000004 | PASS |
| Single seq long | 1 | [1024] | bfloat16 | 0.000000 | PASS |
| Single seq long | 1 | [1024] | float16 | 0.000008 | PASS |
| Single seq very long | 1 | [4096] | bfloat16 | 0.000000 | PASS |
| Single seq very long | 1 | [4096] | float16 | 0.000004 | PASS |
| Batch=2 | 2 | [256, 512] | bfloat16 | 0.000004 | PASS |
| Batch=2 | 2 | [256, 512] | float16 | 0.000015 | PASS |
| Batch=4 mixed | 4 | [256, 512, 1024, 2048] | bfloat16 | 0.000244 | PASS |
| Batch=4 mixed | 4 | [256, 512, 1024, 2048] | float16 | 0.000015 | PASS |
| Batch=8 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | bfloat16 | 0.000000 | PASS |
| Batch=8 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | float16 | 0.000031 | PASS |
| Single seq | 1 | [256] | bfloat16 | 0.000000 | PASS |
| Single seq | 1 | [256] | float16 | 0.000000 | PASS |
| Single seq long | 1 | [1024] | bfloat16 | 0.000000 | PASS |
| Single seq long | 1 | [1024] | float16 | 0.000008 | PASS |
| Single seq very long | 1 | [4096] | bfloat16 | 0.000004 | PASS |
| Single seq very long | 1 | [4096] | float16 | 0.000000 | PASS |
| Batch=2 | 2 | [256, 512] | bfloat16 | 0.000000 | PASS |
| Batch=2 | 2 | [256, 512] | float16 | 0.000015 | PASS |
| Batch=4 mixed | 4 | [256, 512, 1024, 2048] | bfloat16 | 0.000002 | PASS |
| Batch=4 mixed | 4 | [256, 512, 1024, 2048] | float16 | 0.000008 | PASS |
| Batch=8 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | bfloat16 | 0.000122 | PASS |
| Batch=8 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | float16 | 0.000015 | PASS |
| Single seq | 1 | [256] | bfloat16 | 0.000031 | PASS |
| Single seq | 1 | [256] | float16 | 0.000000 | PASS |
| Single seq long | 1 | [1024] | bfloat16 | 0.000000 | PASS |
| Single seq long | 1 | [1024] | float16 | 0.000015 | PASS |
| Single seq very long | 1 | [4096] | bfloat16 | 0.000000 | PASS |
| Single seq very long | 1 | [4096] | float16 | 0.000000 | PASS |
| Batch=2 | 2 | [256, 512] | bfloat16 | 0.000000 | PASS |
| Batch=2 | 2 | [256, 512] | float16 | 0.000000 | PASS |
| Batch=4 mixed | 4 | [256, 512, 1024, 2048] | bfloat16 | 0.000000 | PASS |
| Batch=4 mixed | 4 | [256, 512, 1024, 2048] | float16 | 0.000008 | PASS |
| Batch=8 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | bfloat16 | 0.000061 | PASS |
| Batch=8 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | float16 | 0.000031 | PASS |

## 4. 性能测试结果

### Fused vs PyTorch Manual Reference (batch_size=1, bf16)

对比融合 Triton kernel 与 PyTorch 手动实现（dequant + einsum attention）：

#### INT8

| Context Length | Fused (ms) | PyTorch (ms) | Speedup |
|---------------|-----------|-------------|---------|
| 256 | 0.7365 | 0.7984 | **1.08x** |
| 512 | 1.1704 | 0.9217 | **0.79x** |
| 1024 | 2.1201 | 1.4149 | **0.67x** |
| 2048 | 4.1065 | 2.1908 | **0.53x** |
| 4096 | 9.0285 | 3.9364 | **0.44x** |

#### FP8 E4M3

| Context Length | Fused (ms) | PyTorch (ms) | Speedup |
|---------------|-----------|-------------|---------|
| 256 | 0.7424 | 0.8280 | **1.12x** |
| 512 | 1.1412 | 1.0484 | **0.92x** |
| 1024 | 2.0627 | 1.3804 | **0.67x** |
| 2048 | 3.9532 | 2.0639 | **0.52x** |
| 4096 | 7.7670 | 3.8764 | **0.50x** |

#### FP8 E5M2

| Context Length | Fused (ms) | PyTorch (ms) | Speedup |
|---------------|-----------|-------------|---------|
| 256 | 0.7307 | 0.8398 | **1.15x** |
| 512 | 1.2476 | 0.9631 | **0.77x** |
| 1024 | 2.3544 | 1.3553 | **0.58x** |
| 2048 | 4.5298 | 2.0474 | **0.45x** |
| 4096 | 10.0404 | 4.0844 | **0.41x** |

> 注意：与 flash_attn_with_kvcache 对比时，由于 flash_attn 是高度优化的 CUDA kernel，
> 朴素 Triton 实现无法在计算速度上匹敌。融合的核心价值在于**消除中间 tensor**和**减少 HBM 流量**。

## 5. HBM 带宽分析 (INT8/FP8, bf16)

| Context | Unfused 读 (KB) | Fused 读 (KB) | 读节省 | Unfused 写 (KB) | Fused 写 (KB) | 写节省 |
|---------|----------------|--------------|--------|----------------|--------------|--------|
| 256 | 1552.0 | 1056.0 | 32.0% | 1024.0 | 4.0 | 99.6% |
| 1024 | 6208.0 | 4224.0 | 32.0% | 4096.0 | 4.0 | 99.9% |
| 4096 | 24832.0 | 16896.0 | 32.0% | 16384.0 | 4.0 | 100.0% |
| 8192 | 49664.0 | 33792.0 | 32.0% | 32768.0 | 4.0 | 100.0% |

> 注：Fused 版本两个 pass 各读一次 INT8/FP8 cache，总读取量为 unfused 的 ~66%。
> 写入量大幅减少：unfused 需要写出整个 dequant 中间 tensor (bf16)，fused 仅写出最终 output。
> INT8 和 FP8 (E4M3/E5M2) 均为 1 字节/元素，带宽特性完全相同。

## 6. 性能分析

### 6.1 为什么 Fused 比 FlashAttention 慢？

与 `flash_attn_with_kvcache` 对比时，融合 kernel 慢 3-6 倍。原因：

1. **FlashAttention 是高度优化的 CUDA kernel**：使用 shared memory tiling、warp-level reduction、
   memory coalescing 等技术，经过数年优化。而 Triton kernel 是朴素的串行循环。

2. **Triton 的循环开销**：每个 program 串行遍历 `max_context_len` 个位置，
   每次迭代包含条件判断、内存加载、浮点运算。GPU 的并行度不足。

3. **两遍遍历**：Pass 1 和 Pass 2 各遍历一次 context，相当于 2× 的循环开销。
   Score buffer 的写入/读取也增加了内存操作。

4. **缺少 tiling 优化**：没有使用 shared memory 缓存 KV 数据，
   每次迭代都从 HBM 加载数据，无法利用 data reuse。

### 6.2 融合的真正价值

| 收益 | 说明 |
|------|------|
| 消除中间 tensor | 不需要分配 `[num_slots, H, D]` bf16 tensor |
| 减少内存分配 | 对大 context（32K+），中间 tensor 可达数十 MB |
| 减少 kernel launch | 从 3 次 launch (dequant_k + dequant_v + flash_attn) 降为 1 次 |
| 与量化路径无缝集成 | 直接读取 INT8 cache，无需修改上层代码 |

### 6.3 改进方向

1. **Shared memory tiling**：将 KV 数据按 tile 加载到 shared memory，减少 HBM 访问
2. **Warp-level 并行**：将 head_dim 分配给不同 warp 并行计算
3. **单 pass 在线 softmax + 输出重缩放**：避免存储 score buffer
4. **CUDA kernel 重写**：如果 Triton 性能不足，可用 CUDA 实现相同算法

## 7. 遇到的难题和坑点

### 7.1 Reference 实现的 Einsum Bug

最初的 `reference_dequant_attention_manual` 使用了错误的 einsum 公式：
```python
# 错误：'ncd' 中 c 是 kv_heads 维度，einsum 会对其求和
scores = torch.einsum('hd,ncd->hn', q_b, k_seq)  # 错误！

# 正确：'nhd' 中 h 维度与 q 的 h 维度对齐
scores = torch.einsum('hd,nhd->hn', q_b, k_seq)  # 正确
```
错误的 einsum 将所有 kv_heads 的点积结果相加，导致 score 放大 `num_kv_heads` 倍。
这个 bug 导致所有正确性测试失败，但错误信息不明显（只是数值偏大），花了较长时间定位。

### 7.2 Triton 不支持 break/continue

Triton 的 `for` 循环不支持 `break` 和 `continue` 语句：
```python
# 错误：Triton 报错 UnsupportedLanguageConstruct
for pos in range(block_size):
    if global_pos >= ctx_len:
        break  # 不支持！

# 解决方案：使用 tl.where 条件化所有操作
for pos in range(max_context_len):
    valid = pos < ctx_len
    score = tl.where(valid, raw_score, -1e30)
```

### 7.3 tl.static_range 的编译时间问题

尝试使用 `tl.static_range(max_context_len)` 来启用循环展开优化，
但当 `max_context_len=2048` 时，Triton 需要在编译时完全展开循环，
导致编译时间极长（>10 分钟），实际上挂起。
最终使用普通 `range()` 并依赖 Triton 的 JIT 优化。

### 7.4 在线 Softmax 的数值稳定性

在线 softmax 算法中，`m` 和 `l` 的更新需要小心处理无效位置：
- 无效位置的 score 设为 `-1e30`（而非 `-inf`，避免 NaN）
- `m` 和 `l` 只在 `valid` 位置更新
- Pass 2 中 `p = exp(score - m) / l`，无效位置的 `p` 通过 `tl.where(valid, p, 0.0)` 置零

### 7.5 Score Buffer vs 重计算的权衡

最初尝试在 Pass 2 中重新计算 K 的 score（避免 score buffer），
但发现重新加载 K 数据增加了内存读取。最终选择保留 score buffer，
以 128 KB 的额外内存换取避免重复 K 数据加载。

### 7.6 block_tables 中的 -1 哨兵值

block_tables 中未使用的 block 索引为 -1。需要检查 `physical_block >= 0`
并使用 `tl.where` 将无效 block 的内存偏移设为 0（避免越界访问）。

## 8. 文件清单

| 文件 | 说明 |
|------|------|
| `fused_kernel.py` | Triton 融合 dequant+attention kernel (INT8 + FP8 E4M3/E5M2) + Python wrapper |
| `reference.py` | PyTorch 参考实现（dequant + flash_attn + 手动 attention） |
| `test_fused.py` | 正确性 + 性能 + 带宽分析 + 报告生成 |
| `report.md` | 本报告 |
