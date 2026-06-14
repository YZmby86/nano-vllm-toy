# Fused TurboQuant Decode Attention — 测试报告

> 生成时间: 2026-06-13
> GPU: NVIDIA GeForce RTX 4060 Laptop GPU
> Triton: 3.7.0 | PyTorch: 2.12.0+cu130

---

## 1. 融合算子介绍

### 1.1 背景

TurboQuant (ICLR 2026) 是一种基于随机旋转 + Lloyd-Max 最优标量量化 + QJL 残差的
KV Cache 压缩方案。相比 nano-vllm 现有的 INT8/FP8 逐元素对称量化，TurboQuant 能实现
3 bits/坐标的压缩率（vs INT8 的 8 bits/坐标），同时通过有偏 MSE 阶段 + 无偏 QJL
残差阶段维持内积估计的无偏性。

### 1.2 融合算子列表

| 算子 | 输入 | 输出 | 融合内容 |
|------|------|------|---------|
| `turboquant_mse_score` | 旋转后 query + MSE indices + norms | (BH,N) raw logits | unpack + centroid lookup + q·c + norms scale |
| `turboquant_qjl_score` | sketch后 query + sign bits + res norms | (BH,N) QJL scores | sign unpack + dot + res_norm scale + accumulate |
| `turboquant_fused_decode` | query + 全部压缩 KV + quant values | (BH,D) attention output | MSE + QJL scores + online softmax + value dequant + weighted sum |

### 1.3 与 INT8/FP8 融合方案的比较

| 维度 | fused_dequant_attention (现有) | fused_turboquant (本目录) |
|------|-------------------------------|---------------------------|
| 量化格式 | INT8 / FP8 E4M3 / FP8 E5M2 | Lloyd-Max MSE (1-3 bit) + QJL (1 bit) |
| 存储密度 | 8 bits/coord | 2-4 bits/coord |
| 压缩率 (vs bf16) | ~50% | ~75-87% |
| dequant 复杂度 | scale 乘法 (O(d)) | centroid lookup + bit-unpack (O(d)) |
| 数学性质 | 有偏, 对称缩放 | 有偏 MSE + 无偏 QJL 内积估计 |
| 依赖 | 无额外依赖 | 预计算 Lloyd-Max 码本 + 旋转矩阵 |

## 2. 正确性测试

所有测试用例均已通过。

| Config | BS | Heads | N | D | kB | vB | Dtype | MSE err | Score err | Attn err | Pass |
|--------|----|-------|---|----|----|----|--------|---------|-----------|----------|------|
| Small, d=64 | 1 | 4 | 128 | 64 | 3 | 2 | fp16 | 0.000006 | 0.000006 | 0.000000 | OK |
| Small, d=64 | 1 | 4 | 128 | 64 | 3 | 2 | bf16 | 0.000007 | 0.000006 | 0.000000 | OK |
| Small, d=128 | 1 | 4 | 128 | 128 | 3 | 2 | fp16 | 0.000011 | 0.000011 | 0.000000 | OK |
| Small, d=128 | 1 | 4 | 128 | 128 | 3 | 2 | bf16 | 0.000010 | 0.000011 | 0.000000 | OK |
| Medium | 1 | 8 | 256 | 128 | 3 | 2 | fp16 | 0.000013 | 0.000015 | 0.000000 | OK |
| Medium | 1 | 8 | 256 | 128 | 3 | 2 | bf16 | 0.000017 | 0.000017 | 0.000000 | OK |
| Large | 1 | 8 | 512 | 128 | 3 | 2 | fp16 | 0.000017 | 0.000017 | 0.000000 | OK |
| Large | 1 | 8 | 512 | 128 | 3 | 2 | bf16 | 0.000017 | 0.000017 | 0.000000 | OK |
| Very large | 1 | 8 | 1024 | 128 | 3 | 2 | fp16 | 0.000019 | 0.000019 | 0.000000 | OK |
| Very large | 1 | 8 | 1024 | 128 | 3 | 2 | bf16 | 0.000013 | 0.000017 | 0.000000 | OK |
| Batch=2 | 2 | 8 | 256 | 128 | 3 | 2 | fp16 | 0.000011 | 0.000016 | 0.000000 | OK |
| Batch=2 | 2 | 8 | 256 | 128 | 3 | 2 | bf16 | 0.000019 | 0.000023 | 0.000000 | OK |
| key_bits=2 | 1 | 4 | 128 | 128 | 2 | 2 | fp16 | 0.000110 | 0.000152 | 0.000000 | OK |
| key_bits=2 | 1 | 4 | 128 | 128 | 2 | 2 | bf16 | 0.000041 | 0.000082 | 0.000000 | OK |
| key_bits=4 | 1 | 4 | 128 | 128 | 4 | 2 | fp16 | 0.000012 | 0.000001 | 0.000000 | OK |
| key_bits=4 | 1 | 4 | 128 | 128 | 4 | 2 | bf16 | 0.000010 | 0.000001 | 0.000000 | OK |
| value_bits=4 | 1 | 4 | 128 | 128 | 3 | 4 | fp16 | 0.000010 | 0.000011 | 0.000000 | OK |
| value_bits=4 | 1 | 4 | 128 | 128 | 3 | 4 | bf16 | 0.000010 | 0.000011 | 0.000000 | OK |
| Batch=4, d=64 | 4 | 2 | 64 | 64 | 3 | 2 | fp16 | 0.000003 | 0.000003 | 0.000000 | OK |
| Batch=4, d=64 | 4 | 2 | 64 | 64 | 3 | 2 | bf16 | 0.000006 | 0.000005 | 0.000000 | OK |

全部 20 个测试用例通过。Attn 误差全部为 0（在线 softmax + value dequant 的数值误差极小）。

## 3. 实测峰值显存对比

以下数据通过 `torch.cuda.max_memory_allocated()` 实际测量 Unfused（PyTorch 多步参考实现）与 Fused（Triton 融合 kernel）的峰值显存占用。

测试配置：num_heads=4, head_dim=128, key_bits=3, value_bits=2, dtype=bf16

| Batch | Ctx Len | Unfused Peak(MB) | Fused Peak(MB) | Mem Saved(MB) | Saved % |
|-------|---------|-----------------|---------------|--------------|---------|
| 1 | 256 | 11.48 | 8.48 | 3.00 | 26.1% |
| 1 | 512 | 14.71 | 8.71 | 6.01 | 40.8% |
| 1 | 1024 | 21.17 | 9.16 | 12.01 | 56.8% |
| 1 | 2048 | 34.08 | 10.05 | 24.03 | 70.5% |
| 2 | 256 | 14.72 | 8.71 | 6.00 | 40.8% |
| 2 | 512 | 21.17 | 9.16 | 12.01 | 56.7% |
| 2 | 1024 | 34.09 | 10.06 | 24.03 | 70.5% |
| 2 | 2048 | 59.92 | 11.86 | 48.06 | 80.2% |
| 4 | 256 | 21.18 | 9.18 | 12.01 | 56.7% |
| 4 | 512 | 34.10 | 10.07 | 24.02 | 70.5% |
| 4 | 1024 | 59.93 | 11.87 | 48.06 | 80.2% |
| 4 | 2048 | 111.58 | 15.47 | 96.12 | 86.1% |

**分析**：
- Fused 方案大幅降低了峰值显存，最大节省 86.1%（batch=4, ctx=2048），节省 96 MB
- 节省幅度随 context 长度和 batch size 增大而显著增大
- Fused 峰值显存对 context 长度不敏感（8.48→10.05 MB, batch=1），而 Unfused 随 context 线性增长（11.48→34.08 MB）
- 原因：Unfused 在每一步会产生 `[N, D]` 或 `[BH, N]` 的中间 tensor；Fused 的在线 softmax 消除了 score buffer 和 dequant 中间结果

## 4. 算法说明

### 4.1 TurboQuant Prod (Algorithm 2)

两阶段量化：
1. **MSE 阶段** (b-1 bits): 随机正交旋转 Pi 将单位向量映射到坐标服从 Beta 分布的空间，用预计算的 Lloyd-Max 最优码本量化每个坐标
2. **QJL 阶段** (1 bit): 残差经高斯投影矩阵 S 投影后取符号，存储 ||r||₂ 用于内积缩放

内积估计: `<q, x> = <q, x_mse> + ||r|| * sqrt(pi/2)/d * <S^T·signs, q>`
该估计是**无偏**的 (Theorem 2)。

### 4.2 Triton kernel 设计

1. **Kernel 1 (MSE score)**: Grid=(BH, N/BLOCK_N)，双层循环遍历 packed bytes → bit-unpack → centroid lookup → accumulate q[c]*centroid，最后乘 norms
2. **Kernel 2 (QJL score)**: Grid=(BH, N/BLOCK_N)，8 signs/byte unpacked per iteration，in-place 累加到已有 scores
3. **Kernel 3 (Fused decode)**: Grid=(BH,)，单程序遍历全部 KV tokens，在线 softmax (FlashAttention 风格)，一次完成 MSE+QJL scores + value dequant + weighted sum

### 4.3 关键优化

| 优化 | 说明 |
|------|------|
| Query 前向旋转 | q@Pi^T 和 q@S^T 在 kernel 外预计算一次，避免每 token 重复 |
| 不物化 K 向量 | 直接在压缩表示上计算 <q,k>，消除 O(D) 中间 tensor |
| Bit-packed 存储 | 3bps 存储: 2-bit MSE (2/byte) + 1-bit QJL (8/byte) |
| 在线 softmax | 单 pass 完成 score + softmax + accumulate，不需要 score buffer |

## 5. 局限性

- **码本预计算依赖**: 需要 scipy 进行 Lloyd-Max 数值积分，本项目捆绑预计算 JSON 码本
- **head_dim 限制**: 目前仅支持 d=64,128（有预计算码本），且必须是 32 的倍数（value group quant）
- **PyTorch 参考性能**: 纯 PyTorch 参考实现比 Triton kernel 慢，因为需要多次 bit-unpack + matmul
- **未集成 paged KV cache**: 本目录是独立的实验性 Triton kernel，未集成到 nano-vllm 引擎
- **GPL-3.0 协议**: 本目录的算法源自 turboquant (GPL-3.0)，与项目主体 MIT 协议分离

## 6. 文件清单

| 文件 | 说明 |
|------|------|
| `fused_kernel.py` | 3 个融合 Triton kernel + Python wrappers |
| `reference.py` | PyTorch 参考实现 (旋转, 量化, bit-packing, reference attention) |
| `test_fused.py` | 正确性 + 显存分析测试 |
| `codebooks/` | 预计算 Lloyd-Max 码本 JSON (d=64,128; bits=1,2,3) |
| `report.md` | 本报告 |
