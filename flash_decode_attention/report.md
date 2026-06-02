# Flash Decode Attention — 测试报告

> 生成时间: 2026-05-05 09:36:58
> GPU: NVIDIA GeForce RTX 4060 Laptop GPU
> Triton: 3.1.0 | PyTorch: 2.5.1+cu121

---

## 1. 架构设计介绍

### 1.1 背景

在 LLM decode 阶段，attention 计算需要将单个 query token 与整个 KV cache 进行点积。
当 KV cache 启用 INT8/FP8 量化时，标准路径为：

| 步骤 | 操作 | 内存开销 |
|------|------|----------|
| 1 | `dequant_kvcache` — 将整个 INT8 cache 反量化为 FP16/BF16 | 分配 `[num_slots, H, D]` 中间 tensor |
| 2 | `flash_attn_with_kvcache` — 在 FP16/BF16 KV 上计算 attention | 读取完整 FP16/BF16 cache |

问题：
- 分配巨大的中间 tensor（4096 slots × 8 heads × 128 dim × 2 bytes = 8 MB）
- INT8 数据被读取一次（写出 FP16），FP16 数据再被 FlashAttention 读取一次 — **重复读取**
- 中间 tensor 的写入和读取是纯带宽浪费

### 1.2 融合方案：单遍在线 Softmax

本实现采用**单遍在线 Softmax** 算法，将反量化直接融合到 attention 计算中，
在寄存器内完成 INT8→FP32 转换并立即参与 QK 点积和 PV 累加：

```
初始化: m = -1e30, l = 0, o = 0

for each KV position:
    k = fp32(k_cache_int8) * k_scale       // 寄存器内反量化
    score = dot(q, k) * softmax_scale
    m_new = max(m, score)
    correction = exp(m - m_new)
    o = o * correction + exp(score - m_new) * v   // 重缩放 + 累加
    l = l * correction + exp(score - m_new)
    m = m_new

output = o / l
```

与已有 `fused_dequant_attention/` 的两遍方案的关键区别：

| 指标 | 两遍方案 | 单遍方案（本实现） |
|------|----------|-------------------|
| KV cache 遍历次数 | 2 次 | **1 次** |
| Score buffer | 需要 `[B, H, ctx]` FP32 | **无需** |
| 中间内存 | Score buffer (128KB+) | **零** |
| KV cache 读取 | 2× | **1×** |

### 1.3 支持的路径组合

通过 `PAGED` 和 `USE_DEQUANT` 两个编译期参数控制：

| PAGED | USE_DEQUANT | 场景 |
|-------|-------------|------|
| True  | True        | INT8/FP8 量化 KV cache + paged attention（核心融合路径） |
| True  | False       | FP16/BF16 KV cache + paged attention |
| False | False       | FP16/BF16 contiguous KV cache（简单场景） |

支持的量化格式：INT8、FP8 E4M3、FP8 E5M2。通过 k_cache 的 dtype 自动选择对应的 kernel。

### 1.4 Dequant 公式

对称量化，无 zero_point：
```
quantize:   x_int8 = int8(x_fp32 / scale)    where scale = max(|x|) / 127 + 1e-8
dequantize: x_fp32 = fp32(x_int8) * scale
```
INT8 和 FP8 (E4M3/E5M2) 使用相同的量化/反量化公式，区别仅在于存储类型。

## 2. 技术亮点

### 2.1 单遍在线 Softmax (Single-Pass Online Softmax)

使用 Milakov & Gimelshein 的在线 softmax 算法，一次遍历完成全部计算：
- 不需要两遍遍历（先求 score，再累加 V）
- 不需要存储 score buffer
- 每个 KV 位置只从 HBM 读取一次

关键实现细节：
- 初始化 `m = -1e30`（非 `-inf`），避免 `exp(-inf - (-inf)) = NaN`
- 无效位置 score 设为 `-1e30`，保证 `exp(score - m)` 不产生 NaN
- 所有累加在 FP32 精度下进行

### 2.2 零中间 Tensor

| 指标 | Unfused | Fused (两遍) | Fused (单遍) |
|------|---------|-------------|-------------|
| Dequant 中间 tensor | `[num_slots, H, D]` bf16 | 无 | 无 |
| Score buffer | 无 | `[B, H, ctx]` fp32 | **无** |
| KV cache 读取次数 | 2× | 2× | **1×** |
| 总 HBM 写入 | 大（中间 tensor） | 中（score buf） | **最小** |

### 2.3 Paged Attention 支持

通过 `block_tables` 支持 paged KV cache，与 nano-vllm 的 block manager 完全兼容。
使用位运算优化 block 索引计算：
```python
block_i = pos >> block_shift   # pos // block_size
local_pos = pos & block_mask   # pos % block_size
```

### 2.4 多路径设计

通过 `tl.constexpr` 编译期参数选择路径：
- **FP16/BF16 路径**：直接加载 cache 数据，转 FP32 计算
- **INT8 dequant 路径**：加载 INT8 数据，乘以 scale 反量化为 FP32
- **FP8 E4M3 dequant 路径**：加载 FP8 E4M3 数据，转 FP32 后乘以 scale
- **FP8 E5M2 dequant 路径**：加载 FP8 E5M2 数据，转 FP32 后乘以 scale

所有路径共享在线 softmax 逻辑和输出写入代码。FP8 路径通过单独的 kernel 函数实现，
Triton 根据传入 tensor 的 dtype 自动选择正确的指针类型。

### 2.5 Head Dim 分半策略

将 `head_dim` 分为两个 `half_dim` 向量 `o1` 和 `o2`，降低单个寄存器组的压力：
```python
q1 = q[:half_dim]; q2 = q[half_dim:]
# ... 分别计算 ...
o1 += alpha * v1; o2 += alpha * v2
```

## 3. 正确性测试结果

- 测试用例数: 60
- 通过: 60/60
- 最大误差: 0.000122

| 配置 | batch | context_lens | dtype | 最大误差 | 结果 |
|------|-------|-------------|-------|---------|------|
| Single seq | 1 | [256] | fp16 | 0.000000 | PASS |
| Single seq | 1 | [256] | bf16 | 0.000000 | PASS |
| Single seq long | 1 | [1024] | fp16 | 0.000004 | PASS |
| Single seq long | 1 | [1024] | bf16 | 0.000000 | PASS |
| Single seq very long | 1 | [2048] | fp16 | 0.000000 | PASS |
| Single seq very long | 1 | [2048] | bf16 | 0.000000 | PASS |
| Batch=2 | 2 | [256, 512] | fp16 | 0.000004 | PASS |
| Batch=2 | 2 | [256, 512] | bf16 | 0.000000 | PASS |
| Batch=4 mixed | 4 | [256, 512, 1024, 2048] | fp16 | 0.000002 | PASS |
| Batch=4 mixed | 4 | [256, 512, 1024, 2048] | bf16 | 0.000015 | PASS |
| Batch=8 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | fp16 | 0.000004 | PASS |
| Batch=8 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | bf16 | 0.000031 | PASS |
| Single seq dequant | 1 | [256] | fp16 | 0.000015 | PASS |
| Single seq dequant | 1 | [256] | bf16 | 0.000000 | PASS |
| Single seq long dequant | 1 | [1024] | fp16 | 0.000008 | PASS |
| Single seq long dequant | 1 | [1024] | bf16 | 0.000000 | PASS |
| Single seq very long dequant | 1 | [2048] | fp16 | 0.000008 | PASS |
| Single seq very long dequant | 1 | [2048] | bf16 | 0.000000 | PASS |
| Batch=2 dequant | 2 | [256, 512] | fp16 | 0.000000 | PASS |
| Batch=2 dequant | 2 | [256, 512] | bf16 | 0.000000 | PASS |
| Batch=4 mixed dequant | 4 | [256, 512, 1024, 2048] | fp16 | 0.000031 | PASS |
| Batch=4 mixed dequant | 4 | [256, 512, 1024, 2048] | bf16 | 0.000000 | PASS |
| Batch=8 dequant | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | fp16 | 0.000015 | PASS |
| Batch=8 dequant | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | bf16 | 0.000000 | PASS |
| Single seq fp8_e4m3 | 1 | [256] | fp16 | 0.000000 | PASS |
| Single seq fp8_e4m3 | 1 | [256] | bf16 | 0.000000 | PASS |
| Single seq long fp8_e4m3 | 1 | [1024] | fp16 | 0.000002 | PASS |
| Single seq long fp8_e4m3 | 1 | [1024] | bf16 | 0.000000 | PASS |
| Single seq very long fp8_e4m3 | 1 | [2048] | fp16 | 0.000008 | PASS |
| Single seq very long fp8_e4m3 | 1 | [2048] | bf16 | 0.000000 | PASS |
| Batch=2 fp8_e4m3 | 2 | [256, 512] | fp16 | 0.000000 | PASS |
| Batch=2 fp8_e4m3 | 2 | [256, 512] | bf16 | 0.000122 | PASS |
| Batch=4 mixed fp8_e4m3 | 4 | [256, 512, 1024, 2048] | fp16 | 0.000031 | PASS |
| Batch=4 mixed fp8_e4m3 | 4 | [256, 512, 1024, 2048] | bf16 | 0.000061 | PASS |
| Batch=8 fp8_e4m3 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | fp16 | 0.000015 | PASS |
| Batch=8 fp8_e4m3 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | bf16 | 0.000031 | PASS |
| Single seq fp8_e5m2 | 1 | [256] | fp16 | 0.000002 | PASS |
| Single seq fp8_e5m2 | 1 | [256] | bf16 | 0.000000 | PASS |
| Single seq long fp8_e5m2 | 1 | [1024] | fp16 | 0.000031 | PASS |
| Single seq long fp8_e5m2 | 1 | [1024] | bf16 | 0.000000 | PASS |
| Single seq very long fp8_e5m2 | 1 | [2048] | fp16 | 0.000002 | PASS |
| Single seq very long fp8_e5m2 | 1 | [2048] | bf16 | 0.000000 | PASS |
| Batch=2 fp8_e5m2 | 2 | [256, 512] | fp16 | 0.000031 | PASS |
| Batch=2 fp8_e5m2 | 2 | [256, 512] | bf16 | 0.000000 | PASS |
| Batch=4 mixed fp8_e5m2 | 4 | [256, 512, 1024, 2048] | fp16 | 0.000008 | PASS |
| Batch=4 mixed fp8_e5m2 | 4 | [256, 512, 1024, 2048] | bf16 | 0.000000 | PASS |
| Batch=8 fp8_e5m2 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | fp16 | 0.000015 | PASS |
| Batch=8 fp8_e5m2 | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | bf16 | 0.000015 | PASS |
| Single seq contiguous | 1 | [256] | fp16 | 0.000000 | PASS |
| Single seq contiguous | 1 | [256] | bf16 | 0.000000 | PASS |
| Single seq long contiguous | 1 | [1024] | fp16 | 0.000001 | PASS |
| Single seq long contiguous | 1 | [1024] | bf16 | 0.000000 | PASS |
| Single seq very long contiguous | 1 | [2048] | fp16 | 0.000002 | PASS |
| Single seq very long contiguous | 1 | [2048] | bf16 | 0.000000 | PASS |
| Batch=2 contiguous | 2 | [256, 512] | fp16 | 0.000000 | PASS |
| Batch=2 contiguous | 2 | [256, 512] | bf16 | 0.000000 | PASS |
| Batch=4 mixed contiguous | 4 | [256, 512, 1024, 2048] | fp16 | 0.000004 | PASS |
| Batch=4 mixed contiguous | 4 | [256, 512, 1024, 2048] | bf16 | 0.000000 | PASS |
| Batch=8 contiguous | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | fp16 | 0.000004 | PASS |
| Batch=8 contiguous | 8 | [128, 256, 384, 512, 640, 768, 896, 1024] | bf16 | 0.000000 | PASS |

## 4. 性能测试结果

### Fused (单遍) vs Unfused (dequant + flash_decode) — batch_size=1, fp16

#### INT8

| Context Length | Fused (ms) | Unfused (ms) | Speedup |
|---------------|-----------|-------------|---------|
| 256 | 0.7021 | 0.5529 | **0.79x** |
| 512 | 1.0605 | 1.0212 | **0.96x** |
| 1024 | 1.9954 | 1.8550 | **0.93x** |
| 2048 | 3.8291 | 3.5807 | **0.94x** |
| 4096 | 7.5391 | 7.0100 | **0.93x** |

#### FP8 E4M3

| Context Length | Fused (ms) | Unfused (ms) | Speedup |
|---------------|-----------|-------------|---------|
| 256 | 0.7990 | 0.7653 | **0.96x** |
| 512 | 1.0501 | 0.9977 | **0.95x** |
| 1024 | 2.0182 | 1.9430 | **0.96x** |
| 2048 | 3.8560 | 3.6535 | **0.95x** |
| 4096 | 7.7389 | 7.0498 | **0.91x** |

#### FP8 E5M2

| Context Length | Fused (ms) | Unfused (ms) | Speedup |
|---------------|-----------|-------------|---------|
| 256 | 0.6731 | 0.5525 | **0.82x** |
| 512 | 1.0704 | 0.9945 | **0.93x** |
| 1024 | 2.0180 | 1.8615 | **0.92x** |
| 2048 | 3.8922 | 3.5791 | **0.92x** |
| 4096 | 7.6773 | 7.0116 | **0.91x** |

### Single-Pass vs Two-Pass 对比 (INT8)

| Context Length | Single-Pass (ms) | Two-Pass (ms) |
|---------------|-----------------|---------------|
| 256 | 0.7021 | 0.7085 |
| 512 | 1.0605 | 1.1272 |
| 1024 | 1.9954 | 2.1184 |
| 2048 | 3.8291 | 4.1001 |
| 4096 | 7.5391 | 8.0480 |

## 5. HBM 带宽分析 (INT8/FP8, bf16)

| Context | Unfused 读 (KB) | Fused 读 (KB) | 读节省 | Unfused 写 (KB) | Fused 写 (KB) | 写节省 |
|---------|----------------|--------------|--------|----------------|--------------|--------|
| 256 | 1552.0 | 528.0 | 66% | 1024.0 | 2.0 | 100% |
| 1024 | 6208.0 | 2112.0 | 66% | 4096.0 | 2.0 | 100% |
| 4096 | 24832.0 | 8448.0 | 66% | 16384.0 | 2.0 | 100% |
| 8192 | 49664.0 | 16896.0 | 66% | 32768.0 | 2.0 | 100% |

> 注：单遍融合方案每个 KV 位置只从 HBM 读取一次 INT8/FP8 数据 + scale，
> 在寄存器中完成反量化和 attention 计算，无需中间 tensor。
> 相比 unfused 路径（读两次 KV：一次 dequant，一次 attention），读取量减少约 50%。
> INT8 和 FP8 (E4M3/E5M2) 均为 1 字节/元素，带宽特性完全相同。

## 6. 性能分析

### 6.1 核心价值

| 收益 | 说明 |
|------|------|
| 消除中间 tensor | 不需要分配 `[num_slots, H, D]` bf16 tensor |
| 消除 score buffer | 不需要 `[B, H, ctx_len]` fp32 score buffer |
| 减少 KV cache 读取 | 从 2× 降为 1×（单遍 vs 两遍） |
| 减少 kernel launch | 从 3 次 launch 降为 1 次 |
| 与量化路径无缝集成 | 直接读取 INT8/FP8 cache，无需修改上层代码 |

### 6.2 与 FlashAttention 的对比

由于 flash_attn 是高度优化的 CUDA kernel（shared memory tiling、warp-level reduction、
memory coalescing），朴素 Triton 实现难以在绝对速度上匹敌。
但融合的核心价值在于：

1. **消除中间 tensor 分配**：对大 context（32K+），中间 tensor 可达数十 MB
2. **减少 HBM 流量**：INT8/FP8 数据只读一次，无 FP16 中间写出
3. **减少 kernel launch**：单一 kernel 完成全部计算

### 6.3 改进方向

1. **Shared memory tiling**：将 KV 数据按 tile 加载到 shared memory，减少 HBM 访问
2. **Warp-level 并行**：将 head_dim 分配给不同 warp 并行计算
3. **CUDA kernel 重写**：如果 Triton 性能不足，可用 CUDA 实现相同算法

## 7. 遇到的难题和坑点

### 7.1 在线 Softmax 的数值稳定性

单遍在线 softmax 中，当 `m` 从 `-inf` 更新到第一个有效 score 时，
`exp(-inf - score)` 会溢出。解决方案是初始化 `m = -1e30` 而非 `-inf`，
保证 `exp(-1e30 - score)` 下溢为 0 而非产生 NaN。

### 7.2 Triton 不支持 break/continue

与两遍方案相同，Triton 的 `for` 循环不支持 `break` 和 `continue`。
所有位置都必须遍历，通过 `tl.where(valid, ...)` 条件化操作。

### 7.3 tl.static_range 的编译时间问题

使用 `tl.static_range(max_context_len)` 会导致编译时完全展开循环，
当 `max_context_len=2048` 时编译时间 >10 分钟。
解决方案：使用普通 `range()`，依赖 Triton 的 JIT 优化。

### 7.4 单遍 vs 两遍的权衡

单遍方案虽然减少了 KV cache 读取次数，但每个位置都需要执行输出重缩放
（`o = o * correction`），增加了浮点运算量。在计算密集型场景下，
两遍方案可能因为更好的计算结构而更快。但对于 decode 阶段（memory-bound），
减少内存访问是更重要的优化。

### 7.5 block_tables 中的 -1 哨兵值

block_tables 中未使用的 block 索引为 -1。需要检查 `physical_block >= 0`
并使用 `tl.where` 将无效 block 的内存偏移设为 0（避免越界访问）。

### 7.6 Contiguous 模式的 stride 计算

Contiguous cache `(B, S, H, D)` 的 stride 需要作为 constexpr 传入 kernel，
因为 Triton 无法在编译时推断动态维度的 stride。通过 `context_len_stride`
参数传递 `S * H * D` 的值。

### 7.7 FP8 格式支持的实现方式

FP8 (E4M3/E5M2) 的反量化公式与 INT8 完全相同：`fp32(fp8_value) * scale`。
Triton 通过传入 tensor 的 dtype 自动推断指针类型，因此 kernel 代码体完全一致，
只需要不同的 `@triton.jit` 函数名让 Triton 分别编译。

量化时需要额外的 `clamp(x/scale, -127, 127)` 步骤，因为 FP8 类型的 `.to()` 转换
不像 INT8 那样自动截断溢出值。这与 `nanovllm/layers/kv_quant.py` 中的 FP8 kernel 一致。

## 8. 文件清单

| 文件 | 说明 |
|------|------|
| `flash_decode_kernel.py` | Triton 单遍 flash decode kernel (INT8 + FP8 E4M3/E5M2) + Python wrapper |
| `reference.py` | PyTorch 参考实现（paged/int8/fp8/contiguous） |
| `test_flash_decode.py` | 正确性 + 性能 + 带宽分析 + 报告生成 |
| `report.md` | 本报告 |
