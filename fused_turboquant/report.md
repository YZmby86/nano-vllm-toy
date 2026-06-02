# Fused TurboQuant Decode Attention — 测试报告

> 生成时间: 2026-05-19 23:14:31
> GPU: NVIDIA GeForce RTX 4060 Laptop GPU
> Triton: 3.1.0 | PyTorch: 2.5.1+cu121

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

### 1.3 与现有融合算子的比较

| 维度 | fused_dequant_attention (现有) | fused_turboquant (本目录) |
|------|-------------------------------|---------------------------|
| 量化格式 | INT8 / FP8 E4M3 / FP8 E5M2 | Lloyd-Max MSE (1-3 bit) + QJL (1 bit) |
| 存储密度 | 8 bits/coord | 2-4 bits/coord |
| 压缩率 (vs bf16) | ~50% | ~75-87% |
| dequant 复杂度 | scale 乘法 (O(d)) | centroid lookup + bit-unpack (O(d)) |
| 数学性质 | 有偏, 对称缩放 | 有偏 MSE + 无偏 QJL 内积估计 |
| 依赖 | 无额外依赖 | 预计算 Lloyd-Max 码本 + 旋转矩阵 |

## 2. 正确性测试

| Config                 |  BS | Heads |     N |    D |  kB |  vB |  Dtype |   MSE err |  Score err |   Attn err |  Pass |
| ----------------------:| ---:| -----:| -----:| ----:| ---:| ---:| ------:| ---------:| ----------:| ----------:| -----:|
| Small, d=64            |   1 |     4 |   128 |   64 |   3 |   2 | torch.float16 |  0.000006 |   0.000006 |   0.000000 |    OK |
| Small, d=64            |   1 |     4 |   128 |   64 |   3 |   2 | torch.bfloat16 |  0.000007 |   0.000006 |   0.000000 |    OK |
| Small, d=128           |   1 |     4 |   128 |  128 |   3 |   2 | torch.float16 |  0.000011 |   0.000011 |   0.000000 |    OK |
| Small, d=128           |   1 |     4 |   128 |  128 |   3 |   2 | torch.bfloat16 |  0.000010 |   0.000011 |   0.000000 |    OK |
| Medium                 |   1 |     8 |   256 |  128 |   3 |   2 | torch.float16 |  0.000013 |   0.000015 |   0.000000 |    OK |
| Medium                 |   1 |     8 |   256 |  128 |   3 |   2 | torch.bfloat16 |  0.000017 |   0.000017 |   0.000000 |    OK |
| Large                  |   1 |     8 |   512 |  128 |   3 |   2 | torch.float16 |  0.000017 |   0.000017 |   0.000000 |    OK |
| Large                  |   1 |     8 |   512 |  128 |   3 |   2 | torch.bfloat16 |  0.000017 |   0.000017 |   0.000000 |    OK |
| Very large             |   1 |     8 |  1024 |  128 |   3 |   2 | torch.float16 |  0.000019 |   0.000019 |   0.000000 |    OK |
| Very large             |   1 |     8 |  1024 |  128 |   3 |   2 | torch.bfloat16 |  0.000013 |   0.000017 |   0.000000 |    OK |
| Batch=2                |   2 |     8 |   256 |  128 |   3 |   2 | torch.float16 |  0.000015 |   0.000017 |   0.000000 |    OK |
| Batch=2                |   2 |     8 |   256 |  128 |   3 |   2 | torch.bfloat16 |  0.000013 |   0.000015 |   0.000000 |    OK |
| key_bits=2             |   1 |     4 |   128 |  128 |   2 |   2 | torch.float16 |  0.000013 |   0.000015 |   0.000001 |    OK |
| key_bits=2             |   1 |     4 |   128 |  128 |   2 |   2 | torch.bfloat16 |  0.000009 |   0.000019 |   0.000000 |    OK |
| key_bits=4             |   1 |     4 |   128 |  128 |   4 |   2 | torch.float16 |  0.000011 |   0.000011 |   0.000000 |    OK |
| key_bits=4             |   1 |     4 |   128 |  128 |   4 |   2 | torch.bfloat16 |  0.000010 |   0.000010 |   0.000000 |    OK |
| value_bits=4           |   1 |     4 |   128 |  128 |   3 |   4 | torch.float16 |  0.000011 |   0.000011 |   0.000000 |    OK |
| value_bits=4           |   1 |     4 |   128 |  128 |   3 |   4 | torch.bfloat16 |  0.000010 |   0.000011 |   0.000000 |    OK |
| Batch=4, d=64          |   4 |     2 |    64 |   64 |   3 |   2 | torch.float16 |  0.000009 |   0.000010 |   0.000000 |    OK |
| Batch=4, d=64          |   4 |     2 |    64 |   64 |   3 |   2 | torch.bfloat16 |  0.000005 |   0.000005 |   0.000000 |    OK |

  **总计: 20/20 通过** (最大误差: 1.907349e-05)

## 3. 性能测试

### 3.1 Score 计算 (MSE + QJL)

|  ctx_len |   Fused (ms) |   PyTorch (ms) |  Speedup |
| --------:| ------------:| --------------:| --------:|
|      256 |       0.1094 |         0.4136 |    3.78x |
|      512 |       0.2086 |         0.3968 |    1.90x |
|     1024 |       0.1125 |         0.4641 |    4.13x |
|     2048 |       0.1093 |         0.6561 |    6.00x |
|     4096 |       0.1096 |         1.1180 |   10.20x |

### 3.2 Fused Decode (Score + Softmax + Value)

|  ctx_len |   Fused (ms) |   PyTorch (ms) |  Speedup |
| --------:| ------------:| --------------:| --------:|
|      256 |       0.2867 |         0.5720 |    1.99x |
|      512 |       0.4695 |         0.7220 |    1.54x |
|     1024 |       0.6163 |         0.7030 |    1.14x |
|     2048 |       1.1781 |         1.4361 |    1.22x |
|     4096 |       2.3230 |         1.7786 |    0.77x |

## 4. 内存带宽分析

|  ctx_len |  PyTorch (KB) |   Fused (KB) |   Saved |
| --------:| -------------:| ------------:| -------:|
|      256 |         537.0 |         49.0 |  90.9% |
|      512 |        1074.0 |         98.0 |  90.9% |
|     1024 |        2148.0 |        196.0 |  90.9% |
|     2048 |        4296.0 |        392.0 |  90.9% |
|     4096 |        8592.0 |        784.0 |  90.9% |

## 5. 算法说明

### 5.1 TurboQuant Prod (Algorithm 2)

两阶段量化：
1. **MSE 阶段** (b-1 bits): 随机正交旋转 Pi 将单位向量映射到坐标服从 Beta 分布的空间, 用预计算的 Lloyd-Max 最优码本量化每个坐标
2. **QJL 阶段** (1 bit): 残差经高斯投影矩阵 S 投影后取符号, 存储 ||r||_2 用于内积缩放

内积估计: `<q, x> = <q, x_mse> + ||r|| * sqrt(pi/2)/d * <S^T·signs, q>`
该估计是**无偏**的 (Theorem 2)。

## 6. 实现要点

### 6.1 Triton kernel 设计

1. **Kernel 1 (MSE score)**: Grid=(BH, N/BLOCK_N), 双层循环遍历 packed bytes → bit-unpack → centroid lookup →accumulate q[c]*centroid, 最后乘 norms
2. **Kernel 2 (QJL score)**: Grid=(BH, N/BLOCK_N), 8 signs/byte unpacked per iteration, in-place 累加到已有 scores
3. **Kernel 3 (Fused decode)**: Grid=(BH,), 单程序遍历全部 KV tokens, 在线 softmax (FlashAttention 风格), 一次完成 MSE+QJL scores + value dequant + weighted sum

### 6.2 关键优化

| 优化 | 说明 |
|------|------|
| Query 前向旋转 | q@Pi^T 和 q@S^T 在 kernel 外预计算一次, 避免每 token 重复 |
| 不物化 K 向量 | 直接在压缩表示上计算 <q,k>, 消除 O(D) 中间 tensor |
| Bit-packed 存储 | 3bps 存储: 2-bit MSE (2/byte) + 1-bit QJL (8/byte) |
| 在线 softmax | 单 pass 完成 score + softmax + accumulate, 不需要 score buffer |

## 7. 局限性

- **码本预计算依赖**: 需要 scipy 进行 Lloyd-Max 数值积分, 本项目捆绑预计算 JSON 码本
- **head_dim 限制**: 目前仅支持 d=64,128 (有预计算码本), 且必须是 32 的倍数 (value group quant)
- **PyTorch 参考性能**: 纯 PyTorch 参考实现比 Triton kernel 慢, 因为需要多次 bit-unpack + matmul
- **未集成 paged KV cache**: 本目录是独立的实验性 Triton kernel, 未集成到 nano-vllm 引擎
- **GPL-3.0 协议**: 本目录的算法源自 turboquant (GPL-3.0), 与项目主体 MIT 协议分离

## 8. 文件清单

| 文件 | 说明 |
|------|------|
| `fused_kernel.py` | 3 个融合 Triton kernel + Python wrappers |
| `reference.py` | PyTorch 参考实现 (旋转, 量化, bit-packing, reference attention) |
| `test_fused.py` | 正确性 + 性能 + 带宽分析 + 报告生成 |
| `codebooks/` | 预计算 Lloyd-Max 码本 JSON (d=64,128; bits=1,2,3) |
| `report.md` | 本报告 |
