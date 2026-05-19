import torch
import triton
import os
from datetime import datetime
from reference import reference_dequant_attention, reference_dequant_attention_manual
from fused_kernel import fused_dequant_attention, fused_dequant_attention_fp8

DEVICE = "cuda"
REPORT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report.md")


def make_paged_kv_cache(batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks, quant_format="int8"):
    """Create a paged INT8/FP8 KV cache with valid data for each sequence."""
    D = num_kv_heads * head_dim
    if quant_format == "int8":
        cache_dtype = torch.int8
    elif quant_format == "fp8_e4m3":
        cache_dtype = torch.float8_e4m3fn
    elif quant_format == "fp8_e5m2":
        cache_dtype = torch.float8_e5m2
    else:
        raise ValueError(f"Unknown quant_format: {quant_format}")
    k_cache = torch.zeros(num_blocks, block_size, D, dtype=cache_dtype, device=DEVICE)
    v_cache = torch.zeros(num_blocks, block_size, D, dtype=cache_dtype, device=DEVICE)
    k_scale = torch.zeros(num_blocks, block_size, num_kv_heads, dtype=torch.float32, device=DEVICE)
    v_scale = torch.zeros(num_blocks, block_size, num_kv_heads, dtype=torch.float32, device=DEVICE)

    # Assign blocks to sequences and fill with data
    block_tables = torch.full((batch_size, num_blocks), -1, dtype=torch.int32, device=DEVICE)
    block_counter = 0

    for b in range(batch_size):
        ctx_len = context_lens[b].item()
        num_needed_blocks = (ctx_len + block_size - 1) // block_size
        for i in range(num_needed_blocks):
            block_tables[b, i] = block_counter
            block_counter += 1

    # Fill cache with random data and compute proper scales
    for b in range(batch_size):
        ctx_len = context_lens[b].item()
        for i in range(block_tables.shape[1]):
            blk = block_tables[b, i].item()
            if blk < 0:
                break
            for p in range(block_size):
                global_pos = i * block_size + p
                if global_pos >= ctx_len:
                    break
                for h in range(num_kv_heads):
                    # Random FP32 data
                    k_data = torch.randn(head_dim, device=DEVICE) * 0.5
                    v_data = torch.randn(head_dim, device=DEVICE) * 0.5

                    # Compute scale and quantize
                    k_s = k_data.abs().max() / 127.0 + 1e-8
                    v_s = v_data.abs().max() / 127.0 + 1e-8

                    if quant_format == "int8":
                        k_int8 = (k_data / k_s).to(torch.int8)
                        v_int8 = (v_data / v_s).to(torch.int8)
                    else:
                        k_int8 = torch.clamp(k_data / k_s, -127, 127).to(cache_dtype)
                        v_int8 = torch.clamp(v_data / v_s, -127, 127).to(cache_dtype)

                    # Store in cache
                    offset = h * head_dim
                    k_cache[blk, p, offset:offset + head_dim] = k_int8
                    v_cache[blk, p, offset:offset + head_dim] = v_int8
                    k_scale[blk, p, h] = k_s
                    v_scale[blk, p, h] = v_s

    return k_cache, v_cache, k_scale, v_scale, block_tables


def check_correctness(name, batch_size, context_lens_list, num_kv_heads, head_dim, block_size, dtype, atol, quant_format="int8"):
    context_lens = torch.tensor(context_lens_list, dtype=torch.int32, device=DEVICE)
    max_ctx = max(context_lens_list)
    num_blocks_needed = sum((cl + block_size - 1) // block_size for cl in context_lens_list)
    num_blocks = num_blocks_needed + 4  # extra padding

    k_cache, v_cache, k_scale, v_scale, block_tables = make_paged_kv_cache(
        batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks, quant_format
    )

    q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device=DEVICE)
    softmax_scale = head_dim ** -0.5

    # Reference (manual PyTorch, no flash_attn dependency)
    ref_out = reference_dequant_attention_manual(
        q, k_cache, v_cache, k_scale, v_scale,
        block_tables, context_lens, softmax_scale,
        block_size, num_kv_heads, head_dim, quant_format,
    )

    # Fused
    if quant_format == "int8":
        fused_out = fused_dequant_attention(
            q, k_cache, v_cache, k_scale, v_scale,
            block_tables, context_lens, softmax_scale,
            block_size,
        )
    else:
        fused_out = fused_dequant_attention_fp8(
            q, k_cache, v_cache, k_scale, v_scale,
            block_tables, context_lens, softmax_scale,
            block_size, format=quant_format,
        )

    err = (ref_out - fused_out).abs().max().item()
    passed = err <= atol
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}: batch={batch_size}, ctx={context_lens_list}, dtype={dtype}, max_err={err:.6f}")

    return {"name": name, "batch_size": batch_size, "context_lens": context_lens_list,
            "dtype": str(dtype), "max_err": err, "passed": passed}


def test_correctness():
    print("=" * 70)
    print("Correctness Tests")
    print("=" * 70)

    num_kv_heads, head_dim, block_size = 8, 128, 256
    results = []

    configs = [
        ("Single seq", 1, [256]),
        ("Single seq long", 1, [1024]),
        ("Single seq very long", 1, [4096]),
        ("Batch=2", 2, [256, 512]),
        ("Batch=4 mixed", 4, [256, 512, 1024, 2048]),
        ("Batch=8", 8, [128, 256, 384, 512, 640, 768, 896, 1024]),
    ]

    # INT8 tests
    print("\n--- INT8 ---")
    for name, bs, ctx_list in configs:
        for dtype, atol in [(torch.bfloat16, 0.08), (torch.float16, 0.05)]:
            r = check_correctness(name, bs, ctx_list, num_kv_heads, head_dim, block_size, dtype, atol, "int8")
            results.append(r)

    # FP8 E4M3 tests
    print("\n--- FP8 E4M3 ---")
    for name, bs, ctx_list in configs:
        for dtype, atol in [(torch.bfloat16, 0.08), (torch.float16, 0.05)]:
            r = check_correctness(name, bs, ctx_list, num_kv_heads, head_dim, block_size, dtype, atol, "fp8_e4m3")
            results.append(r)

    # FP8 E5M2 tests
    print("\n--- FP8 E5M2 ---")
    for name, bs, ctx_list in configs:
        for dtype, atol in [(torch.bfloat16, 0.08), (torch.float16, 0.05)]:
            r = check_correctness(name, bs, ctx_list, num_kv_heads, head_dim, block_size, dtype, atol, "fp8_e5m2")
            results.append(r)

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    print(f"\n  Result: {passed}/{total} passed\n")
    return results


def benchmark_fn(fn, warmup=100, rep=1000):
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
    print("Performance Benchmark (bf16 output)")
    print("=" * 70)

    num_kv_heads, head_dim, block_size = 8, 128, 256
    dtype = torch.bfloat16
    batch_size = 1

    all_results = {}
    for fmt in ["int8", "fp8_e4m3", "fp8_e5m2"]:
        print(f"\n  --- {fmt.upper()} ---")
        print(f"  Config: batch_size={batch_size}, num_kv_heads={num_kv_heads}, head_dim={head_dim}, block_size={block_size}")
        print(f"  {'ctx_len':>8}  {'Fused (ms)':>12}  {'PyTorch (ms)':>14}  {'Speedup':>8}")
        print(f"  {'-'*8}  {'-'*12}  {'-'*14}  {'-'*8}")

        fmt_results = []
        for ctx_len in [256, 512, 1024, 2048, 4096]:
            context_lens = torch.tensor([ctx_len], dtype=torch.int32, device=DEVICE)
            num_blocks_needed = (ctx_len + block_size - 1) // block_size
            num_blocks = num_blocks_needed + 2

            k_cache, v_cache, k_scale, v_scale, block_tables = make_paged_kv_cache(
                batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks, fmt
            )
            q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device=DEVICE)
            softmax_scale = head_dim ** -0.5

            if fmt == "int8":
                def fused_fn():
                    return fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale,
                                                   block_tables, context_lens, softmax_scale, block_size)
            else:
                def fused_fn():
                    return fused_dequant_attention_fp8(q, k_cache, v_cache, k_scale, v_scale,
                                                       block_tables, context_lens, softmax_scale, block_size, format=fmt)

            def manual_fn():
                return reference_dequant_attention_manual(q, k_cache, v_cache, k_scale, v_scale,
                                                          block_tables, context_lens, softmax_scale,
                                                          block_size, num_kv_heads, head_dim, fmt)

            fused_ms = benchmark_fn(fused_fn)
            manual_ms = benchmark_fn(manual_fn)
            speedup = manual_ms / fused_ms

            print(f"  {ctx_len:>8}  {fused_ms:>12.4f}  {manual_ms:>14.4f}  {speedup:>7.2f}x")
            fmt_results.append({"ctx_len": ctx_len, "fused_ms": fused_ms,
                                "manual_ms": manual_ms, "speedup": speedup})

        all_results[fmt] = fmt_results

    return all_results


def test_bandwidth():
    print("\n" + "=" * 70)
    print("Memory Bandwidth Analysis (INT8/FP8, bf16)")
    print("=" * 70)

    num_kv_heads, head_dim, block_size = 8, 128, 256
    D = num_kv_heads * head_dim  # 1024

    print(f"\n  Per-token cache sizes:")
    print(f"    K/V data:  {D} bytes (INT8) each = {2*D} bytes total")
    print(f"    K/V scale: {num_kv_heads * 4} bytes (FP32) each = {2*num_kv_heads*4} bytes total")
    print(f"    Dequant output: {2*D*2} bytes (bf16) each = {2*2*D*2} bytes total")

    print(f"\n  {'ctx_len':>8}  {'Unfused R (KB)':>14}  {'Fused R (KB)':>13}  {'Read Saved':>10}  {'Unfused W (KB)':>15}  {'Fused W (KB)':>13}  {'Write Saved':>12}")
    print(f"  {'-'*8}  {'-'*14}  {'-'*13}  {'-'*10}  {'-'*15}  {'-'*13}  {'-'*12}")

    bw_results = []
    for ctx_len in [256, 1024, 4096, 8192]:
        # Unfused reads: read INT8 cache + scale, write dequant bf16, then flash_attn reads bf16
        unfused_dequant_read = ctx_len * 2 * (D + num_kv_heads * 4)  # INT8 data + FP32 scale
        unfused_dequant_write = ctx_len * 2 * D * 2  # bf16 dequant output (K + V)
        unfused_attn_read = ctx_len * 2 * D * 2  # flash_attn reads bf16 K + V
        unfused_read = unfused_dequant_read + unfused_attn_read
        unfused_write = unfused_dequant_write

        # Fused reads: read INT8 cache + scale once per pass (2 passes), compute directly
        fused_read = ctx_len * 2 * (D + num_kv_heads * 4) * 2  # INT8 data + FP32 scale, 2 passes
        fused_write = D * 2 * 2  # only write final output (bf16, per head = head_dim * 2 bytes * num_kv_heads, but we write per-program)

        read_saved = (1 - fused_read / unfused_read) * 100
        write_saved = (1 - fused_write / unfused_write) * 100 if unfused_write > 0 else 0

        print(f"  {ctx_len:>8}  {unfused_read/1024:>14.1f}  {fused_read/1024:>13.1f}  {read_saved:>9.1f}%  "
              f"{unfused_write/1024:>15.1f}  {fused_write/1024:>13.1f}  {write_saved:>11.1f}%")

        bw_results.append({"ctx_len": ctx_len, "unfused_read_kb": unfused_read/1024,
                           "fused_read_kb": fused_read/1024, "read_saved_pct": read_saved,
                           "unfused_write_kb": unfused_write/1024, "fused_write_kb": fused_write/1024,
                           "write_saved_pct": write_saved})

    return bw_results


def generate_report(correctness_results, benchmark_results, bandwidth_results):
    gpu_name = torch.cuda.get_device_name()
    triton_ver = triton.__version__
    torch_ver = torch.__version__
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    total = len(correctness_results)
    passed = sum(1 for r in correctness_results if r["passed"])
    max_err = max(r["max_err"] for r in correctness_results)

    lines = []
    lines.append("# Fused Dequant + Attention — 测试报告")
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
    lines.append("在 LLM decode 阶段，启用 KV cache 量化（INT8/FP8）后，attention 的计算路径为：")
    lines.append("")
    lines.append("| 步骤 | 操作 | 内存开销 |")
    lines.append("|------|------|----------|")
    lines.append("| 1 | `dequant_kvcache` — 将整个 INT8/FP8 cache 反量化为 FP16/BF16 | 分配 `[num_slots, H, D]` 中间 tensor |")
    lines.append("| 2 | `flash_attn_with_kvcache` — 在 FP16/BF16 KV 上计算 attention | 读取完整 FP16/BF16 cache |")
    lines.append("")
    lines.append("问题：")
    lines.append("- 分配一个巨大的中间 tensor（如 4096 slots × 8 heads × 128 dim × 2 bytes = 8 MB）")
    lines.append("- INT8 数据被读取一次（写出 FP16），FP16 数据再被 FlashAttention 读取一次 — **重复读取**")
    lines.append("- 中间 tensor 的写入和读取是纯带宽浪费")
    lines.append("")
    lines.append("### 1.2 融合方案")
    lines.append("")
    lines.append("将反量化直接融合到 attention 计算中，在寄存器内完成 INT8→FP32 转换并立即参与 QK 点积和 PV 累加：")
    lines.append("")
    lines.append("```")
    lines.append("grid = (batch_size * num_kv_heads,)")
    lines.append("每个 program 处理一个 (sequence, head) 对：")
    lines.append("  Pass 1: 遍历 context 位置，计算 QK 分数 + 在线 softmax 统计量")
    lines.append("    for each position:")
    lines.append("      k = fp32(k_cache_int8) * k_scale   // 寄存器内反量化")
    lines.append("      score = dot(q, k) * softmax_scale")
    lines.append("      更新 max/sum (online softmax)")
    lines.append("  Pass 2: 遍历 context 位置，加权累加 V")
    lines.append("    for each position:")
    lines.append("      v = fp32(v_cache_int8) * v_scale   // 寄存器内反量化")
    lines.append("      p = exp(score - max) / sum")
    lines.append("      o += p * v")
    lines.append("```")
    lines.append("")
    lines.append("### 1.3 Dequant 公式")
    lines.append("")
    lines.append("对称量化，无 zero_point：")
    lines.append("```")
    lines.append("quantize:   x_int8 = int8(x_fp32 / scale)    where scale = max(|x|) / 127 + 1e-8")
    lines.append("dequantize: x_fp32 = fp32(x_int8) * scale")
    lines.append("```")
    lines.append("INT8 和 FP8 (E4M3/E5M2) 使用相同的量化/反量化公式，区别仅在于存储类型。")
    lines.append("")

    # Section 2
    lines.append("## 2. 技术亮点")
    lines.append("")
    lines.append("### 2.1 在线 Softmax (Online Softmax)")
    lines.append("")
    lines.append("使用 Milakov & Gimelshein 的在线 softmax 算法，一次遍历完成 softmax：")
    lines.append("```python")
    lines.append("score = dot(q, k_dequant) * softmax_scale")
    lines.append("m_new = max(m_old, score)")
    lines.append("l_new = l_old * exp(m_old - m_new) + exp(score - m_new)")
    lines.append("o = o * exp(m_old - m_new)  # rescale accumulated output")
    lines.append("```")
    lines.append("避免两遍遍历（先求 max，再求 exp/sum），减少 cache 读取次数。")
    lines.append("")
    lines.append("### 2.2 两遍 Attention (Two-Pass)")
    lines.append("")
    lines.append("虽然在线 softmax 可以一遍完成，但需要存储所有位置的 score 用于 V 累加。")
    lines.append("采用两遍策略：")
    lines.append("- Pass 1: 计算所有 score + 最终 max/sum 统计量")
    lines.append("- Pass 2: 使用最终统计量归一化 score，累加加权 V")
    lines.append("")
    lines.append("Score buffer 大小: `batch_size × num_kv_heads × context_len × 4 bytes`")
    lines.append("对 batch=1, ctx=4096, heads=8: 仅 128 KB，可接受。")
    lines.append("")
    lines.append("### 2.3 零中间 Dequant Tensor")
    lines.append("")
    lines.append("| 指标 | Unfused | Fused |")
    lines.append("|------|---------|-------|")
    lines.append("| Dequant 中间 tensor | `[num_slots, H, D]` bf16 | 无 |")
    lines.append("| KV cache 读取次数 | 2× (dequant + flash_attn) | 2× (两个 pass 各读一次) |")
    lines.append("| 内存分配 | 1 大 tensor + score buf | 仅 score buf |")
    lines.append("")
    lines.append("### 2.4 Paged Attention 支持")
    lines.append("")
    lines.append("通过 `block_tables` 支持 paged KV cache，与 nano-vllm 的 block manager 完全兼容。")
    lines.append("每个 program 遍历 `block_tables[seq_idx, :]` 找到物理 block，按 `(block, position)` 访问 cache。")
    lines.append("")
    lines.append("### 2.5 Bit Shift 优化")
    lines.append("")
    lines.append("block_size 为 2 的幂时，使用位运算替代整数除法和取模：")
    lines.append("```python")
    lines.append("block_i = pos >> block_shift   # pos // block_size")
    lines.append("local_pos = pos & block_mask   # pos % block_size")
    lines.append("```")
    lines.append("")

    # Section 3
    lines.append("## 3. 正确性测试结果")
    lines.append("")
    lines.append(f"- 测试用例数: {total}")
    lines.append(f"- 通过: {passed}/{total}")
    lines.append(f"- 最大误差: {max_err:.6f}")
    lines.append("")
    lines.append("| 配置 | batch | context_lens | dtype | 最大误差 | 结果 |")
    lines.append("|------|-------|-------------|-------|---------|------|")
    for r in correctness_results:
        dtype_short = r["dtype"].replace("torch.", "")
        status = "PASS" if r["passed"] else "**FAIL**"
        ctx_str = str(r["context_lens"])
        lines.append(f"| {r['name']} | {r['batch_size']} | {ctx_str} | {dtype_short} | {r['max_err']:.6f} | {status} |")
    lines.append("")

    # Section 4
    lines.append("## 4. 性能测试结果")
    lines.append("")
    lines.append("### Fused vs PyTorch Manual Reference (batch_size=1, bf16)")
    lines.append("")
    lines.append("对比融合 Triton kernel 与 PyTorch 手动实现（dequant + einsum attention）：")
    lines.append("")

    fmt_labels = {"int8": "INT8", "fp8_e4m3": "FP8 E4M3", "fp8_e5m2": "FP8 E5M2"}
    for fmt, label in fmt_labels.items():
        lines.append(f"#### {label}")
        lines.append("")
        lines.append("| Context Length | Fused (ms) | PyTorch (ms) | Speedup |")
        lines.append("|---------------|-----------|-------------|---------|")
        for r in benchmark_results.get(fmt, []):
            lines.append(f"| {r['ctx_len']} | {r['fused_ms']:.4f} | {r['manual_ms']:.4f} | **{r['speedup']:.2f}x** |")
        lines.append("")

    lines.append("> 注意：与 flash_attn_with_kvcache 对比时，由于 flash_attn 是高度优化的 CUDA kernel，")
    lines.append("> 朴素 Triton 实现无法在计算速度上匹敌。融合的核心价值在于**消除中间 tensor**和**减少 HBM 流量**。")
    lines.append("")

    # Section 5
    lines.append("## 5. HBM 带宽分析 (INT8/FP8, bf16)")
    lines.append("")
    lines.append("| Context | Unfused 读 (KB) | Fused 读 (KB) | 读节省 | Unfused 写 (KB) | Fused 写 (KB) | 写节省 |")
    lines.append("|---------|----------------|--------------|--------|----------------|--------------|--------|")
    for r in bandwidth_results:
        lines.append(f"| {r['ctx_len']} | {r['unfused_read_kb']:.1f} | {r['fused_read_kb']:.1f} | {r['read_saved_pct']:.1f}% | "
                     f"{r['unfused_write_kb']:.1f} | {r['fused_write_kb']:.1f} | {r['write_saved_pct']:.1f}% |")
    lines.append("")
    lines.append("> 注：Fused 版本两个 pass 各读一次 INT8/FP8 cache，总读取量为 unfused 的 ~66%。")
    lines.append("> 写入量大幅减少：unfused 需要写出整个 dequant 中间 tensor (bf16)，fused 仅写出最终 output。")
    lines.append("> INT8 和 FP8 (E4M3/E5M2) 均为 1 字节/元素，带宽特性完全相同。")
    lines.append("")

    # Section 6
    lines.append("## 6. 性能分析")
    lines.append("")
    lines.append("### 6.1 为什么 Fused 比 FlashAttention 慢？")
    lines.append("")
    lines.append("与 `flash_attn_with_kvcache` 对比时，融合 kernel 慢 3-6 倍。原因：")
    lines.append("")
    lines.append("1. **FlashAttention 是高度优化的 CUDA kernel**：使用 shared memory tiling、warp-level reduction、")
    lines.append("   memory coalescing 等技术，经过数年优化。而 Triton kernel 是朴素的串行循环。")
    lines.append("")
    lines.append("2. **Triton 的循环开销**：每个 program 串行遍历 `max_context_len` 个位置，")
    lines.append("   每次迭代包含条件判断、内存加载、浮点运算。GPU 的并行度不足。")
    lines.append("")
    lines.append("3. **两遍遍历**：Pass 1 和 Pass 2 各遍历一次 context，相当于 2× 的循环开销。")
    lines.append("   Score buffer 的写入/读取也增加了内存操作。")
    lines.append("")
    lines.append("4. **缺少 tiling 优化**：没有使用 shared memory 缓存 KV 数据，")
    lines.append("   每次迭代都从 HBM 加载数据，无法利用 data reuse。")
    lines.append("")
    lines.append("### 6.2 融合的真正价值")
    lines.append("")
    lines.append("| 收益 | 说明 |")
    lines.append("|------|------|")
    lines.append("| 消除中间 tensor | 不需要分配 `[num_slots, H, D]` bf16 tensor |")
    lines.append("| 减少内存分配 | 对大 context（32K+），中间 tensor 可达数十 MB |")
    lines.append("| 减少 kernel launch | 从 3 次 launch (dequant_k + dequant_v + flash_attn) 降为 1 次 |")
    lines.append("| 与量化路径无缝集成 | 直接读取 INT8 cache，无需修改上层代码 |")
    lines.append("")
    lines.append("### 6.3 改进方向")
    lines.append("")
    lines.append("1. **Shared memory tiling**：将 KV 数据按 tile 加载到 shared memory，减少 HBM 访问")
    lines.append("2. **Warp-level 并行**：将 head_dim 分配给不同 warp 并行计算")
    lines.append("3. **单 pass 在线 softmax + 输出重缩放**：避免存储 score buffer")
    lines.append("4. **CUDA kernel 重写**：如果 Triton 性能不足，可用 CUDA 实现相同算法")
    lines.append("")

    # Section 7
    lines.append("## 7. 遇到的难题和坑点")
    lines.append("")
    lines.append("### 7.1 Reference 实现的 Einsum Bug")
    lines.append("")
    lines.append("最初的 `reference_dequant_attention_manual` 使用了错误的 einsum 公式：")
    lines.append("```python")
    lines.append("# 错误：'ncd' 中 c 是 kv_heads 维度，einsum 会对其求和")
    lines.append("scores = torch.einsum('hd,ncd->hn', q_b, k_seq)  # 错误！")
    lines.append("")
    lines.append("# 正确：'nhd' 中 h 维度与 q 的 h 维度对齐")
    lines.append("scores = torch.einsum('hd,nhd->hn', q_b, k_seq)  # 正确")
    lines.append("```")
    lines.append("错误的 einsum 将所有 kv_heads 的点积结果相加，导致 score 放大 `num_kv_heads` 倍。")
    lines.append("这个 bug 导致所有正确性测试失败，但错误信息不明显（只是数值偏大），花了较长时间定位。")
    lines.append("")
    lines.append("### 7.2 Triton 不支持 break/continue")
    lines.append("")
    lines.append("Triton 的 `for` 循环不支持 `break` 和 `continue` 语句：")
    lines.append("```python")
    lines.append("# 错误：Triton 报错 UnsupportedLanguageConstruct")
    lines.append("for pos in range(block_size):")
    lines.append("    if global_pos >= ctx_len:")
    lines.append("        break  # 不支持！")
    lines.append("")
    lines.append("# 解决方案：使用 tl.where 条件化所有操作")
    lines.append("for pos in range(max_context_len):")
    lines.append("    valid = pos < ctx_len")
    lines.append("    score = tl.where(valid, raw_score, -1e30)")
    lines.append("```")
    lines.append("")
    lines.append("### 7.3 tl.static_range 的编译时间问题")
    lines.append("")
    lines.append("尝试使用 `tl.static_range(max_context_len)` 来启用循环展开优化，")
    lines.append("但当 `max_context_len=2048` 时，Triton 需要在编译时完全展开循环，")
    lines.append("导致编译时间极长（>10 分钟），实际上挂起。")
    lines.append("最终使用普通 `range()` 并依赖 Triton 的 JIT 优化。")
    lines.append("")
    lines.append("### 7.4 在线 Softmax 的数值稳定性")
    lines.append("")
    lines.append("在线 softmax 算法中，`m` 和 `l` 的更新需要小心处理无效位置：")
    lines.append("- 无效位置的 score 设为 `-1e30`（而非 `-inf`，避免 NaN）")
    lines.append("- `m` 和 `l` 只在 `valid` 位置更新")
    lines.append("- Pass 2 中 `p = exp(score - m) / l`，无效位置的 `p` 通过 `tl.where(valid, p, 0.0)` 置零")
    lines.append("")
    lines.append("### 7.5 Score Buffer vs 重计算的权衡")
    lines.append("")
    lines.append("最初尝试在 Pass 2 中重新计算 K 的 score（避免 score buffer），")
    lines.append("但发现重新加载 K 数据增加了内存读取。最终选择保留 score buffer，")
    lines.append("以 128 KB 的额外内存换取避免重复 K 数据加载。")
    lines.append("")
    lines.append("### 7.6 block_tables 中的 -1 哨兵值")
    lines.append("")
    lines.append("block_tables 中未使用的 block 索引为 -1。需要检查 `physical_block >= 0`")
    lines.append("并使用 `tl.where` 将无效 block 的内存偏移设为 0（避免越界访问）。")
    lines.append("")

    # Section 8
    lines.append("## 8. 文件清单")
    lines.append("")
    lines.append("| 文件 | 说明 |")
    lines.append("|------|------|")
    lines.append("| `fused_kernel.py` | Triton 融合 dequant+attention kernel (INT8 + FP8 E4M3/E5M2) + Python wrapper |")
    lines.append("| `reference.py` | PyTorch 参考实现（dequant + flash_attn + 手动 attention） |")
    lines.append("| `test_fused.py` | 正确性 + 性能 + 带宽分析 + 报告生成 |")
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
