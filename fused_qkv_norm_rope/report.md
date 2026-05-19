# Fused QKV Split + RMSNorm + RoPE — 测试报告

> 生成时间: 2026-05-03 19:09:14
> GPU: NVIDIA GeForce RTX 4060 Laptop GPU
> Triton: 3.1.0 | PyTorch: 2.5.1+cu121

---

## 1. 融合算子介绍

### 1.1 背景

在 Transformer 模型的 Attention 层中，QKV 投影后需要对 Q、K 执行 RMSNorm 和 RoPE（旋转位置编码）。
原始实现将这些操作拆分为多个独立 kernel 串行执行：

| 步骤 | 操作 | Kernel 数 |
|------|------|----------|
| 1 | `torch.split` — 拆分 Q/K/V | 1 |
| 2 | `rms_norm(q)` — Q 的 RMSNorm | 1 |
| 3 | `rms_norm(k)` — K 的 RMSNorm | 1 |
| 4 | `apply_rotary_emb(q, k)` — RoPE 变换 | 1 |
| **合计** | | **4 次 kernel launch** |

每次 kernel launch 有固定的 CUDA 调度开销（~5-10μs），且每个 kernel 独立读写 HBM，
导致 Q/K 数据被重复读取 3 次、写入 3 次。

### 1.2 融合方案

将上述 4 步融合为 **单个 Triton kernel**，以 `(token, head)` 为并行粒度：

```
grid = (N * (num_heads + num_kv_heads),)
每个 program:
  1. 从 qkv buffer 分两半加载数据 (x1, x2)
  2. 计算 RMSNorm: var = (sum(x1²) + sum(x2²)) / head_dim
  3. 加载 cos/sin，执行 GPT-NeoX 风格 RoPE 旋转
  4. 通过 masked store 写入 q_out 或 k_out
```

V 不需要 Norm/RoPE，通过 PyTorch 直接切片提取。

## 2. 技术亮点

### 2.1 单 Kernel 统一处理 Q/K

使用 `tl.where(is_q, ...)` 条件选择 + masked store，在一个 kernel 中同时处理 Q 和 K head，
避免两次 kernel launch。Grid 布局：

```python
total_heads = num_heads + num_kv_heads  # constexpr
idx = tl.program_id(0)
token_idx = idx // total_heads
local_idx = idx % total_heads
is_q = local_idx < num_heads
```

### 2.2 两半加载策略

Triton 无法高效 split 寄存器 tensor。解决方案：将 head_dim 分为两个 half_dim 分别加载，
第二半命中 L1 cache（与第一半地址相邻）。RMSNorm 的方差通过合并两半的平方和计算：

```python
var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / head_dim
```

### 2.3 全程 float32 精度

RMSNorm 和 RoPE 的所有算术在 float32 中完成，仅在最终写回时转为输出 dtype（bf16/fp16），
与参考实现的数值行为一致。

### 2.4 零中间 tensor

融合后不需要任何中间 tensor。原始实现中 split、norm、rope 各自产生临时 tensor，
融合后从 qkv buffer 直接读取、在寄存器中完成全部计算、直接写入最终输出。

### 2.5 HBM 流量对比

| 指标 | Unfused | Fused | 节省 |
|------|---------|-------|------|
| Kernel launches | 4 | 1 | 75% |
| QKV 数据读取次数 | 3x | 1x | 67% |
| Q/K 数据写入次数 | 3x | 1x | 67% |
| 中间 tensor | 多个 | 0 | 100% |

## 3. 正确性测试结果

- 测试用例数: 54
- 通过: 54/54
- 最大 Q 误差: 0.062500
- 最大 K 误差: 0.062500

测试覆盖：
- 模型配置: Qwen3-0.6B (GQA 16:8), MHA (8:8), MQA (16:1)
- head_dim: 64, 128, 256
- dtype: bfloat16, float16, float32
- N (batch tokens): 1, 16, 64

| 配置 | dtype | N=1 | N=16 | N=64 |
|------|-------|-----|------|------|
| Qwen3-0.6B (16Q/8KV/128d) | bfloat16 | PASS | PASS | PASS 
| Qwen3-0.6B (16Q/8KV/128d) | float16 | PASS | PASS | PASS 
| Qwen3-0.6B (16Q/8KV/128d) | float32 | PASS | PASS | PASS 
| Qwen3-1.7B (16Q/8KV/128d) | bfloat16 | PASS | PASS | PASS 
| Qwen3-1.7B (16Q/8KV/128d) | float16 | PASS | PASS | PASS 
| Qwen3-1.7B (16Q/8KV/128d) | float32 | PASS | PASS | PASS 
| MHA (8Q/8KV/128d) | bfloat16 | PASS | PASS | PASS 
| MHA (8Q/8KV/128d) | float16 | PASS | PASS | PASS 
| MHA (8Q/8KV/128d) | float32 | PASS | PASS | PASS 
| MQA (16Q/1KV/128d) | bfloat16 | PASS | PASS | PASS 
| MQA (16Q/1KV/128d) | float16 | PASS | PASS | PASS 
| MQA (16Q/1KV/128d) | float32 | PASS | PASS | PASS 
| head_dim=64 (16Q/8KV/64d) | bfloat16 | PASS | PASS | PASS 
| head_dim=64 (16Q/8KV/64d) | float16 | PASS | PASS | PASS 
| head_dim=64 (16Q/8KV/64d) | float32 | PASS | PASS | PASS 
| head_dim=256 (16Q/8KV/256d) | bfloat16 | PASS | PASS | PASS 
| head_dim=256 (16Q/8KV/256d) | float16 | PASS | PASS | PASS 
| head_dim=256 (16Q/8KV/256d) | float32 | PASS | PASS | PASS 

## 4. 性能测试结果

### Qwen3-0.6B (16Q/8KV/128d)

| N | Fused (ms) | Unfused (ms) | Speedup |
|---|-----------|-------------|---------|
| 1 | 0.0310 | 0.3612 | **11.65x** |
| 4 | 0.0457 | 0.3553 | **7.78x** |
| 16 | 0.0455 | 0.3466 | **7.62x** |
| 64 | 0.0453 | 0.3614 | **7.98x** |
| 256 | 0.1476 | 0.5585 | **3.78x** |
| 1024 | 0.5631 | 1.5814 | **2.81x** |

### head_dim=64 (16Q/8KV/64d)

| N | Fused (ms) | Unfused (ms) | Speedup |
|---|-----------|-------------|---------|
| 1 | 0.0318 | 0.7341 | **23.05x** |
| 4 | 0.0524 | 0.4430 | **8.45x** |
| 16 | 0.0467 | 0.4444 | **9.52x** |
| 64 | 0.0459 | 0.4624 | **10.08x** |
| 256 | 0.0998 | 0.3935 | **3.94x** |
| 1024 | 0.3721 | 0.8969 | **2.41x** |

### head_dim=256 (16Q/8KV/256d)

| N | Fused (ms) | Unfused (ms) | Speedup |
|---|-----------|-------------|---------|
| 1 | 0.0315 | 0.4430 | **14.08x** |
| 4 | 0.0468 | 0.4709 | **10.06x** |
| 16 | 0.0462 | 0.7191 | **15.56x** |
| 64 | 0.0481 | 0.6710 | **13.94x** |
| 256 | 0.1638 | 0.8239 | **5.03x** |
| 1024 | 0.6631 | 3.1407 | **4.74x** |

## 5. HBM 带宽分析 (Qwen3-0.6B, bf16)

| N | Unfused 读 (KB) | Fused 读 (KB) | 读节省 | Unfused 写 (KB) | Fused 写 (KB) | 写节省 |
|---|----------------|--------------|--------|----------------|--------------|--------|
| 1 | 38.00 | 10.00 | 73.7% | 20.00 | 6.00 | 70.0% |
| 4 | 149.00 | 37.00 | 75.2% | 80.00 | 24.00 | 70.0% |
| 16 | 593.00 | 145.00 | 75.5% | 320.00 | 96.00 | 70.0% |
| 64 | 2369.00 | 577.00 | 75.6% | 1280.00 | 384.00 | 70.0% |
| 256 | 9473.00 | 2305.00 | 75.7% | 5120.00 | 1536.00 | 70.0% |
| 1024 | 37889.00 | 9217.00 | 75.7% | 20480.00 | 6144.00 | 70.0% |

## 6. Kernel Launch 开销分析

测量条件: N=1, Qwen3-0.6B 配置, bf16

| 指标 | 耗时 (ms) |
|------|----------|
| Split only | 0.0030 |
| Full unfused (4 ops) | 0.4504 |
| Fused (1 kernel) | 0.0312 |
| **节省** | **0.4192 ms (93.1%)** |

## 7. 加速比随 N 变化分析

N 越大加速比越低，原因：

1. **Kernel launch 开销占比下降**: Launch 开销是固定成本（~5-10μs/次），N=1 时占 unfused 总时间 ~10%，N=1024 时降到 ~2%
2. **PyTorch 调度开销被摊薄**: unfused 版本的 PyTorch dispatcher、tensor 元数据操作等固定开销与 N 无关，N 大时被大量 token 摊薄
3. **从 memory-bound 转向 compute-bound**: 小 N 时每个 kernel 处理数据少、纯 memory-bound，fusion 省带宽收益大；大 N 时 GPU 算力成为瓶颈，两种方案计算量相同

**结论**: 融合 kernel 的核心价值在 decode 阶段（N=1~64），这正是 LLM serving 的性能关键路径。

## 8. 文件清单

| 文件 | 说明 |
|------|------|
| `fused_kernel.py` | Triton 融合 kernel + Python wrapper |
| `reference.py` | PyTorch 参考实现（未融合） |
| `test_fused.py` | 正确性 + 性能测试脚本 |
| `report.md` | 本报告 |
