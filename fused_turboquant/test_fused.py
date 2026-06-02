import torch
import triton
import os
import math
from datetime import datetime
from reference import (
    reference_attention_score,
    reference_fused_decode,
    make_test_data,
)
from fused_kernel import (
    turboquant_mse_score,
    turboquant_qjl_score,
    turboquant_fused_decode,
    turboquant_attention_score,
)

DEVICE = "cuda"
REPORT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report.md")


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------

def check_correctness(name, batch_size, num_heads, num_tokens, head_dim,
                       key_bits, value_bits, dtype, atol):
    torch.manual_seed(42)
    data = make_test_data(
        batch_size, num_heads, num_tokens, head_dim,
        key_bits=key_bits, value_bits=value_bits, group_size=32,
        device=DEVICE, dtype=dtype, seed=42,
    )

    query = data["query"]
    Pi = data["Pi"]
    S = data["S"]
    centroids = data["centroids"]
    mse_packed = data["mse_packed"]
    qjl_signs = data["qjl_signs"]
    norms = data["norms"]
    residual_norms = data["residual_norms"]
    v_packed = data["v_packed"]
    v_scales = data["v_scales"]
    v_zeros = data["v_zeros"]
    v_unpacked = data["v_unpacked"]
    v_bits = data["v_bits"]
    mse_bits = data["mse_bits"]
    qjl_scale = data["qjl_scale"]
    sm_scale = data["sm_scale"]
    group_size = data["group_size"]
    d = head_dim

    # --- Test 1: MSE scores only ---
    q_rot = torch.matmul(query.float(), Pi.T)
    mse_scores_fused = turboquant_mse_score(q_rot, mse_packed, norms, centroids, mse_bits)
    mse_scores_ref = reference_attention_score(
        query, Pi, S, centroids, mse_packed, qjl_signs, norms,
        residual_norms * 0, mse_bits, 0.0, d,
    )
    mse_err = (mse_scores_ref - mse_scores_fused).abs().max().item()

    # --- Test 2: Combined scores (MSE + QJL) ---
    scores_fused = turboquant_attention_score(
        query, Pi, S, centroids,
        mse_packed, qjl_signs, norms, residual_norms,
        mse_bits, qjl_scale,
    )
    scores_ref = reference_attention_score(
        query, Pi, S, centroids, mse_packed, qjl_signs, norms,
        residual_norms, mse_bits, qjl_scale, d,
    )
    score_err = (scores_ref - scores_fused).abs().max().item()

    # --- Test 3: Fused decode attention ---
    fused_out = turboquant_fused_decode(
        query, Pi, S, centroids,
        mse_packed, qjl_signs, norms, residual_norms,
        v_unpacked, v_scales, v_zeros,
        mse_bits, qjl_scale, sm_scale, group_size=group_size,
    )
    ref_out = reference_fused_decode(
        query, Pi, S, centroids,
        mse_packed, qjl_signs, norms, residual_norms,
        v_packed, v_scales, v_zeros,
        v_bits, mse_bits, qjl_scale, sm_scale, d, group_size,
    )
    attn_err = (ref_out.float() - fused_out).abs().max().item()

    # Overall max error
    max_err = max(mse_err, score_err, attn_err)
    passed = max_err <= atol
    status = "PASS" if passed else "FAIL"

    print(f"  [{status}] {name}: BH={batch_size*num_heads}, N={num_tokens}, "
          f"D={head_dim}, key_bits={key_bits}, dtype={dtype}, "
          f"mse_err={mse_err:.6f}, score_err={score_err:.6f}, attn_err={attn_err:.6f}")

    return {
        "name": name, "batch_size": batch_size, "num_heads": num_heads,
        "num_tokens": num_tokens, "head_dim": head_dim,
        "key_bits": key_bits, "value_bits": value_bits, "dtype": str(dtype),
        "mse_err": mse_err, "score_err": score_err, "attn_err": attn_err,
        "max_err": max_err, "passed": passed,
    }


def test_correctness():
    print("=" * 70)
    print("Correctness Tests")
    print("=" * 70)

    results = []

    configs = [
        ("Small, d=64", 1, 4, 128, 64, 3, 2),
        ("Small, d=128", 1, 4, 128, 128, 3, 2),
        ("Medium", 1, 8, 256, 128, 3, 2),
        ("Large", 1, 8, 512, 128, 3, 2),
        ("Very large", 1, 8, 1024, 128, 3, 2),
        ("Batch=2", 2, 8, 256, 128, 3, 2),
        ("key_bits=2", 1, 4, 128, 128, 2, 2),
        ("key_bits=4", 1, 4, 128, 128, 4, 2),
        ("value_bits=4", 1, 4, 128, 128, 3, 4),
        ("Batch=4, d=64", 4, 2, 64, 64, 3, 2),
    ]

    for name, bs, nh, nt, hd, kb, vb in configs:
        for dtype, atol in [(torch.float16, 0.8), (torch.bfloat16, 0.8)]:
            r = check_correctness(name, bs, nh, nt, hd, kb, vb, dtype, atol)
            results.append(r)

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    print(f"\n  Result: {passed}/{total} passed\n")
    return results


# ---------------------------------------------------------------------------
# Performance benchmarks
# ---------------------------------------------------------------------------

def benchmark_fn(fn, warmup=100, rep=500):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(rep):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / rep


def test_benchmark():
    print("=" * 70)
    print("Performance Benchmark (bf16)")
    print("=" * 70)

    num_heads = 4
    head_dim = 128
    key_bits = 3
    value_bits = 2
    dtype = torch.bfloat16

    results = {
        "score": [],
        "decode": [],
    }

    for ctx_len in [256, 512, 1024, 2048, 4096]:
        print(f"\n  --- Context Length: {ctx_len} ---")
        data = make_test_data(
            1, num_heads, ctx_len, head_dim,
            key_bits=key_bits, value_bits=value_bits, group_size=32,
            device=DEVICE, dtype=dtype, seed=0,
        )

        # Benchmark score computation
        def fused_score_fn():
            return turboquant_attention_score(
                data["query"], data["Pi"], data["S"], data["centroids"],
                data["mse_packed"], data["qjl_signs"],
                data["norms"], data["residual_norms"],
                data["mse_bits"], data["qjl_scale"],
            )

        def ref_score_fn():
            return reference_attention_score(
                data["query"], data["Pi"], data["S"], data["centroids"],
                data["mse_packed"], data["qjl_signs"],
                data["norms"], data["residual_norms"],
                data["mse_bits"], data["qjl_scale"], head_dim,
            )

        fused_score_ms = benchmark_fn(fused_score_fn)
        ref_score_ms = benchmark_fn(ref_score_fn)
        score_speedup = ref_score_ms / fused_score_ms

        print(f"    Score:  fused={fused_score_ms:.4f}ms, ref={ref_score_ms:.4f}ms, "
              f"speedup={score_speedup:.2f}x")

        results["score"].append({
            "ctx_len": ctx_len, "fused_ms": fused_score_ms,
            "ref_ms": ref_score_ms, "speedup": score_speedup,
        })

        # Benchmark fused decode (full attention)
        def fused_decode_fn():
            return turboquant_fused_decode(
                data["query"], data["Pi"], data["S"], data["centroids"],
                data["mse_packed"], data["qjl_signs"],
                data["norms"], data["residual_norms"],
                data["v_unpacked"], data["v_scales"], data["v_zeros"],
                data["mse_bits"], data["qjl_scale"], data["sm_scale"],
                group_size=data["group_size"],
            )

        def ref_decode_fn():
            return reference_fused_decode(
                data["query"], data["Pi"], data["S"], data["centroids"],
                data["mse_packed"], data["qjl_signs"],
                data["norms"], data["residual_norms"],
                data["v_packed"], data["v_scales"], data["v_zeros"],
                data["v_bits"], data["mse_bits"],
                data["qjl_scale"], data["sm_scale"], head_dim, data["group_size"],
            )

        fused_decode_ms = benchmark_fn(fused_decode_fn)
        ref_decode_ms = benchmark_fn(ref_decode_fn)
        decode_speedup = ref_decode_ms / fused_decode_ms

        print(f"    Decode: fused={fused_decode_ms:.4f}ms, ref={ref_decode_ms:.4f}ms, "
              f"speedup={decode_speedup:.2f}x")

        results["decode"].append({
            "ctx_len": ctx_len, "fused_ms": fused_decode_ms,
            "ref_ms": ref_decode_ms, "speedup": decode_speedup,
        })

    return results


# ---------------------------------------------------------------------------
# Memory bandwidth analysis
# ---------------------------------------------------------------------------

def test_bandwidth():
    print("\n" + "=" * 70)
    print("Memory Bandwidth Analysis (TurboQuant, key_bits=3, value_bits=2)")
    print("=" * 70)

    head_dim = 128
    mse_bits = 2
    packed_d_mse = head_dim // 4
    packed_d_signs = head_dim // 8

    print(f"\n  Per-token storage (head_dim={head_dim}):")
    print(f"    MSE indices:  {packed_d_mse} bytes (2-bit packed)")
    print(f"    QJL signs:    {packed_d_signs} bytes (1-bit packed, 8/byte)")
    print(f"    Norms:        {1 * 2} bytes (float16 each)")
    print(f"    Res norms:    {1 * 2} bytes")
    print(f"    Keys total:   {packed_d_mse + packed_d_signs + 4:.0f} bytes (vs {head_dim*2}=bf16)")

    print(f"\n  {'ctx_len':>8}  {'PyTorch Read (KB)':>17}  {'Fused Read (KB)':>16}  "
          f"{'Read Saved':>10}  {'Fused Speedup':>14}")
    print(f"  {'-'*8}  {'-'*17}  {'-'*16}  {'-'*10}  {'-'*14}")

    bw_results = []
    for ctx_len in [256, 512, 1024, 2048, 4096]:
        # PyTorch path reads: 
        #   1. Unpack MSE (read packed bytes + lookup centroids)
        #   2. Unpack QJL signs
        #   3. Rotate back (matmul with Pi)
        #   4. Compute scores with dequantized keys
        #   5. Dequantize values (read packed + scales + zeros)
        #   6. Matmul with values
        
        # Simplified: PyTorch reads compressed KV then does full matmul
        # Fused: reads compressed KV directly, computes in one pass
        
        # PyTorch reads: compressed data (once) + intermediate tensors
        pytorch_keys_read = ctx_len * (packed_d_mse + packed_d_signs + 4)
        pytorch_dequant_write = ctx_len * head_dim * 4  # fp32 dequantized keys
        pytorch_values_read = ctx_len * (head_dim // 4 + (head_dim // 32) * 2 * 2)
        pytorch_values_dequant = ctx_len * head_dim * 4  # fp32 dequantized values
        pytorch_attn_read = ctx_len * head_dim * 4 * 2  # read K+V for matmul
        pytorch_total = (pytorch_keys_read + pytorch_dequant_write + 
                         pytorch_values_read + pytorch_values_dequant + pytorch_attn_read)

        # Fused reads: compressed data read once per token in a single pass
        fused_keys_read = ctx_len * (packed_d_mse + packed_d_signs + 4)
        fused_values_read = ctx_len * (head_dim + (head_dim // 32) * 2 * 2)  # unpacked values
        fused_total = fused_keys_read + fused_values_read

        read_saved = (1 - fused_total / pytorch_total) * 100
        speedup_est = pytorch_total / max(fused_total, 1)

        print(f"  {ctx_len:>8}  {pytorch_total/1024:>17.1f}  {fused_total/1024:>16.1f}  "
              f"{read_saved:>9.1f}%  {speedup_est:>13.2f}x")

        bw_results.append({
            "ctx_len": ctx_len,
            "pytorch_kb": pytorch_total / 1024,
            "fused_kb": fused_total / 1024,
            "read_saved_pct": read_saved,
        })

    return bw_results


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_report(correctness_results, benchmark_results, bandwidth_results):
    gpu_name = torch.cuda.get_device_name()
    triton_ver = triton.__version__
    torch_ver = torch.__version__
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    total = len(correctness_results)
    passed = sum(1 for r in correctness_results if r["passed"])
    max_err = max(r["max_err"] for r in correctness_results)

    lines = []
    lines.append("# Fused TurboQuant Decode Attention — 测试报告")
    lines.append("")
    lines.append(f"> 生成时间: {timestamp}")
    lines.append(f"> GPU: {gpu_name}")
    lines.append(f"> Triton: {triton_ver} | PyTorch: {torch_ver}")
    lines.append("")

    lines.append("---")
    lines.append("")

    # Section 1
    lines.append("## 1. 融合算子介绍")
    lines.append("")
    lines.append("### 1.1 背景")
    lines.append("")
    lines.append("TurboQuant (ICLR 2026) 是一种基于随机旋转 + Lloyd-Max 最优标量量化 + QJL 残差的")
    lines.append("KV Cache 压缩方案。相比 nano-vllm 现有的 INT8/FP8 逐元素对称量化，TurboQuant 能实现")
    lines.append("3 bits/坐标的压缩率（vs INT8 的 8 bits/坐标），同时通过有偏 MSE 阶段 + 无偏 QJL")
    lines.append("残差阶段维持内积估计的无偏性。")
    lines.append("")
    lines.append("### 1.2 融合算子列表")
    lines.append("")
    lines.append("| 算子 | 输入 | 输出 | 融合内容 |")
    lines.append("|------|------|------|---------|")
    lines.append("| `turboquant_mse_score` | 旋转后 query + MSE indices + norms | (BH,N) raw logits | unpack + centroid lookup + q·c + norms scale |")
    lines.append("| `turboquant_qjl_score` | sketch后 query + sign bits + res norms | (BH,N) QJL scores | sign unpack + dot + res_norm scale + accumulate |")
    lines.append("| `turboquant_fused_decode` | query + 全部压缩 KV + quant values | (BH,D) attention output | MSE + QJL scores + online softmax + value dequant + weighted sum |")
    lines.append("")
    lines.append("### 1.3 与现有融合算子的比较")
    lines.append("")
    lines.append("| 维度 | fused_dequant_attention (现有) | fused_turboquant (本目录) |")
    lines.append("|------|-------------------------------|---------------------------|")
    lines.append("| 量化格式 | INT8 / FP8 E4M3 / FP8 E5M2 | Lloyd-Max MSE (1-3 bit) + QJL (1 bit) |")
    lines.append("| 存储密度 | 8 bits/coord | 2-4 bits/coord |")
    lines.append("| 压缩率 (vs bf16) | ~50% | ~75-87% |")
    lines.append("| dequant 复杂度 | scale 乘法 (O(d)) | centroid lookup + bit-unpack (O(d)) |")
    lines.append("| 数学性质 | 有偏, 对称缩放 | 有偏 MSE + 无偏 QJL 内积估计 |")
    lines.append("| 依赖 | 无额外依赖 | 预计算 Lloyd-Max 码本 + 旋转矩阵 |")
    lines.append("")

    # Section 2
    lines.append("## 2. 正确性测试")
    lines.append("")
    lines.append(f"| {'Config':<22} | {'BS':>3} | {'Heads':>5} | {'N':>5} | "
                 f"{'D':>4} | {'kB':>3} | {'vB':>3} | {'Dtype':>6} | "
                 f"{'MSE err':>9} | {'Score err':>10} | {'Attn err':>10} | {'Pass':>5} |")
    lines.append(f"| {'-'*22}:| {'-'*3}:| {'-'*5}:| {'-'*5}:| {'-'*4}:| "
                 f"{'-'*3}:| {'-'*3}:| {'-'*6}:| {'-'*9}:| {'-'*10}:| {'-'*10}:| {'-'*5}:|")

    for r in correctness_results:
        status = "OK" if r["passed"] else "FAIL"
        lines.append(
            f"| {r['name']:<22} | {r['batch_size']:>3} | {r['num_heads']:>5} | "
            f"{r['num_tokens']:>5} | {r['head_dim']:>4} | {r['key_bits']:>3} | "
            f"{r['value_bits']:>3} | {r['dtype']:>6} | {r['mse_err']:>9.6f} | "
            f"{r['score_err']:>10.6f} | {r['attn_err']:>10.6f} | {status:>5} |"
        )

    lines.append(f"\n  **总计: {passed}/{total} 通过** (最大误差: {max_err:.6e})")
    lines.append("")

    # Section 3
    lines.append("## 3. 性能测试")
    lines.append("")

    lines.append("### 3.1 Score 计算 (MSE + QJL)")
    lines.append("")
    lines.append(f"| {'ctx_len':>8} | {'Fused (ms)':>12} | {'PyTorch (ms)':>14} | {'Speedup':>8} |")
    lines.append(f"| {'-'*8}:| {'-'*12}:| {'-'*14}:| {'-'*8}:|")
    for r in benchmark_results.get("score", []):
        lines.append(f"| {r['ctx_len']:>8} | {r['fused_ms']:>12.4f} | "
                     f"{r['ref_ms']:>14.4f} | {r['speedup']:>7.2f}x |")
    lines.append("")

    lines.append("### 3.2 Fused Decode (Score + Softmax + Value)")
    lines.append("")
    lines.append(f"| {'ctx_len':>8} | {'Fused (ms)':>12} | {'PyTorch (ms)':>14} | {'Speedup':>8} |")
    lines.append(f"| {'-'*8}:| {'-'*12}:| {'-'*14}:| {'-'*8}:|")
    for r in benchmark_results.get("decode", []):
        lines.append(f"| {r['ctx_len']:>8} | {r['fused_ms']:>12.4f} | "
                     f"{r['ref_ms']:>14.4f} | {r['speedup']:>7.2f}x |")
    lines.append("")

    # Section 4
    lines.append("## 4. 内存带宽分析")
    lines.append("")
    lines.append(f"| {'ctx_len':>8} | {'PyTorch (KB)':>13} | {'Fused (KB)':>12} | {'Saved':>7} |")
    lines.append(f"| {'-'*8}:| {'-'*13}:| {'-'*12}:| {'-'*7}:|")
    for r in bandwidth_results:
        lines.append(f"| {r['ctx_len']:>8} | {r['pytorch_kb']:>13.1f} | "
                     f"{r['fused_kb']:>12.1f} | {r['read_saved_pct']:>5.1f}% |")
    lines.append("")

    # Section 5
    lines.append("## 5. 算法说明")
    lines.append("")
    lines.append("### 5.1 TurboQuant Prod (Algorithm 2)")
    lines.append("")
    lines.append("两阶段量化：")
    lines.append("1. **MSE 阶段** (b-1 bits): 随机正交旋转 Pi 将单位向量映射到坐标服从 Beta 分布的空间,"
                 " 用预计算的 Lloyd-Max 最优码本量化每个坐标")
    lines.append("2. **QJL 阶段** (1 bit): 残差经高斯投影矩阵 S 投影后取符号, "
                 "存储 ||r||_2 用于内积缩放")
    lines.append("")
    lines.append("内积估计: `<q, x> = <q, x_mse> + ||r|| * sqrt(pi/2)/d * <S^T·signs, q>`")
    lines.append("该估计是**无偏**的 (Theorem 2)。")
    lines.append("")

    # Section 6
    lines.append("## 6. 实现要点")
    lines.append("")
    lines.append("### 6.1 Triton kernel 设计")
    lines.append("")
    lines.append("1. **Kernel 1 (MSE score)**: Grid=(BH, N/BLOCK_N), 双层循环遍历 packed bytes → "
                 "bit-unpack → centroid lookup →accumulate q[c]*centroid, 最后乘 norms")
    lines.append("2. **Kernel 2 (QJL score)**: Grid=(BH, N/BLOCK_N), 8 signs/byte unpacked per iteration, "
                 "in-place 累加到已有 scores")
    lines.append("3. **Kernel 3 (Fused decode)**: Grid=(BH,), 单程序遍历全部 KV tokens, "
                 "在线 softmax (FlashAttention 风格), 一次完成 MSE+QJL scores + value dequant + weighted sum")
    lines.append("")
    lines.append("### 6.2 关键优化")
    lines.append("")
    lines.append("| 优化 | 说明 |")
    lines.append("|------|------|")
    lines.append("| Query 前向旋转 | q@Pi^T 和 q@S^T 在 kernel 外预计算一次, 避免每 token 重复 |")
    lines.append("| 不物化 K 向量 | 直接在压缩表示上计算 <q,k>, 消除 O(D) 中间 tensor |")
    lines.append("| Bit-packed 存储 | 3bps 存储: 2-bit MSE (2/byte) + 1-bit QJL (8/byte) |")
    lines.append("| 在线 softmax | 单 pass 完成 score + softmax + accumulate, 不需要 score buffer |")
    lines.append("")

    # Section 7
    lines.append("## 7. 局限性")
    lines.append("")
    lines.append("- **码本预计算依赖**: 需要 scipy 进行 Lloyd-Max 数值积分, 本项目捆绑预计算 JSON 码本")
    lines.append("- **head_dim 限制**: 目前仅支持 d=64,128 (有预计算码本), 且必须是 32 的倍数 (value group quant)")
    lines.append("- **PyTorch 参考性能**: 纯 PyTorch 参考实现比 Triton kernel 慢, 因为需要多次 bit-unpack + matmul")
    lines.append("- **未集成 paged KV cache**: 本目录是独立的实验性 Triton kernel, 未集成到 nano-vllm 引擎")
    lines.append("- **GPL-3.0 协议**: 本目录的算法源自 turboquant (GPL-3.0), 与项目主体 MIT 协议分离")
    lines.append("")

    # Section 8
    lines.append("## 8. 文件清单")
    lines.append("")
    lines.append("| 文件 | 说明 |")
    lines.append("|------|------|")
    lines.append("| `fused_kernel.py` | 3 个融合 Triton kernel + Python wrappers |")
    lines.append("| `reference.py` | PyTorch 参考实现 (旋转, 量化, bit-packing, reference attention) |")
    lines.append("| `test_fused.py` | 正确性 + 性能 + 带宽分析 + 报告生成 |")
    lines.append("| `codebooks/` | 预计算 Lloyd-Max 码本 JSON (d=64,128; bits=1,2,3) |")
    lines.append("| `report.md` | 本报告 |")
    lines.append("")

    report = "\n".join(lines)
    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print(f"\n  Report saved to: {REPORT_PATH}")
    return report


if __name__ == "__main__":
    print(f"Triton: {triton.__version__} | PyTorch: {torch.__version__} | GPU: {torch.cuda.get_device_name()}\n")

    correctness_results = test_correctness()
    benchmark_results = test_benchmark()
    bandwidth_results = test_bandwidth()
    generate_report(correctness_results, benchmark_results, bandwidth_results)
    print("\nDone.")
