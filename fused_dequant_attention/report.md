# Fused Dequant + Attention — 测试报告

> 生成时间: 2026-06-13
> GPU: NVIDIA GeForce RTX 4060 Laptop GPU
> Triton: 3.7.0 | PyTorch: 2.12.0+cu130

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

测试覆盖 INT8、FP8 E4M3、FP8 E5M2 三种量化格式，支持 bf16/fp16 输出 dtype，batch 从 1 到 8，context 从 256 到 4096。

| 分组 | 配置 | 路径数 | 结果 |
|------|------|-------|------|
| INT8 | Single seq / Batch=2 / Batch=4 / Batch=8, bf16+fp16 | 12 | PASS |
| FP8 E4M3 | Single seq / Batch=2 / Batch=4 / Batch=8, bf16+fp16 | 12 | PASS |
| FP8 E5M2 | Single seq / Batch=2 / Batch=4 / Batch=8, bf16+fp16 | 12 | PASS |

全部 36 个测试用例通过，最大误差 0.000244。

## 4. 实测峰值显存对比

以下数据通过 `torch.cuda.max_memory_allocated()` 实际测量 Unfused（先反量化再 attention）与 Fused（两遍融合 attention）的峰值显存占用。

测试配置：num_kv_heads=8, head_dim=128, block_size=256, dtype=bf16, INT8 量化

| Batch | Ctx Len | Unfused Peak(MB) | Fused Peak(MB) | Mem Saved(MB) | Saved % |
|-------|---------|-----------------|---------------|--------------|---------|
| 1 | 512 | 28.27 | 11.22 | 17.05 | 60.3% |
| 1 | 1024 | 36.34 | 12.25 | 24.08 | 66.3% |
| 1 | 2048 | 54.47 | 14.32 | 40.15 | 73.7% |
| 4 | 512 | 50.32 | 14.33 | 35.99 | 71.5% |
| 4 | 1024 | 80.32 | 20.33 | 59.99 | 74.7% |
| 4 | 2048 | 134.70 | 26.70 | 107.99 | 80.2% |

**分析**：
- Fused 方案显著降低了峰值显存，节省幅度随 context 长度和 batch size 增大而增大
- 节省的核心来源：Unfused 在 dequant 阶段会产生 `[num_slots, H, D]` 的 FP16 中间 tensor，而 fused 直接在寄存器中完成反量化
- 最大 save 达 80.2%（batch=4, ctx=2048），节省 108 MB
- Fused 峰值对 context 长度不敏感（11.22→14.32 MB, batch=1），而 Unfused 随 context 线性增长（28.27→54.47 MB）
- Score buffer（128KB）对峰值显存的影响远小于 dequant 中间 tensor

## 5. 融合的真正价值

| 收益 | 说明 |
|------|------|
| 消除中间 tensor | 不需要分配 `[num_slots, H, D]` bf16 tensor |
| 减少内存分配 | 对大 context（32K+），中间 tensor 可达数十 MB |
| 减少 kernel launch | 从 3 次 launch (dequant_k + dequant_v + flash_attn) 降为 1 次（两遍） |
| 与量化路径无缝集成 | 直接读取 INT8 cache，无需修改上层代码 |

### 改进方向

1. **Shared memory tiling**：将 KV 数据按 tile 加载到 shared memory，减少 HBM 访问
2. **Warp-level 并行**：将 head_dim 分配给不同 warp 并行计算
3. **单 pass 在线 softmax + 输出重缩放**：避免存储 score buffer
4. **CUDA kernel 重写**：如果 Triton 性能不足，可用 CUDA 实现相同算法

## 6. 遇到的难题和坑点

### 6.1 Reference 实现的 Einsum Bug

最初的 `reference_dequant_attention_manual` 使用了错误的 einsum 公式：
```python
# 错误：'ncd' 中 c 是 kv_heads 维度，einsum 会对其求和
scores = torch.einsum('hd,ncd->hn', q_b, k_seq)  # 错误！

# 正确：'nhd' 中 h 维度与 q 的 h 维度对齐
scores = torch.einsum('hd,nhd->hn', q_b, k_seq)  # 正确
```
错误的 einsum 将所有 kv_heads 的点积结果相加，导致 score 放大 `num_kv_heads` 倍。
这个 bug 导致所有正确性测试失败，但错误信息不明显（只是数值偏大），花了较长时间定位。

### 6.2 Triton 不支持 break/continue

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

### 6.3 tl.static_range 的编译时间问题

尝试使用 `tl.static_range(max_context_len)` 来启用循环展开优化，
但当 `max_context_len=2048` 时，Triton 需要在编译时完全展开循环，
导致编译时间极长（>10 分钟），实际上挂起。
最终使用普通 `range()` 并依赖 Triton 的 JIT 优化。

### 6.4 在线 Softmax 的数值稳定性

在线 softmax 算法中，`m` 和 `l` 的更新需要小心处理无效位置：
- 无效位置的 score 设为 `-1e30`（而非 `-inf`，避免 NaN）
- `m` 和 `l` 只在 `valid` 位置更新
- Pass 2 中 `p = exp(score - m) / l`，无效位置的 `p` 通过 `tl.where(valid, p, 0.0)` 置零

### 6.5 Score Buffer vs 重计算的权衡

最初尝试在 Pass 2 中重新计算 K 的 score（避免 score buffer），
但发现重新加载 K 数据增加了内存读取。最终选择保留 score buffer，
以 128 KB 的额外内存换取避免重复 K 数据加载。

### 6.6 block_tables 中的 -1 哨兵值

block_tables 中未使用的 block 索引为 -1。需要检查 `physical_block >= 0`
并使用 `tl.where` 将无效 block 的内存偏移设为 0（避免越界访问）。

## 7. 文件清单

| 文件 | 说明 |
|------|------|
| `fused_kernel.py` | Triton 融合 dequant+attention kernel (INT8 + FP8 E4M3/E5M2) + Python wrapper |
| `reference.py` | PyTorch 参考实现（dequant + flash_attn + 手动 attention） |
| `test_fused.py` | 正确性 + 显存分析测试 |
| `report.md` | 本报告 |
