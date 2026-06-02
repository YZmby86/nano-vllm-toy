"""
Flash Decode Attention — Correctness + Performance Tests + Report Generation
"""
import sys
import os
import time

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flash_decode_kernel import flash_decode_attention
from reference import (
    reference_attention_manual,
    reference_dequant_attention_manual,
    reference_attention_contiguous,
)

# ─── Test Data Helpers ───────────────────────────────────────────────────────


def make_paged_kv_cache_fp16(batch_size, context_lens, num_kv_heads, head_dim,
                             block_size, num_blocks, dtype=torch.float16):
    """Create paged FP16/BF16 KV cache with block tables."""
    k_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim,
                          dtype=dtype, device="cuda") * 0.1
    v_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim,
                          dtype=dtype, device="cuda") * 0.1

    block_tables = torch.full((batch_size, num_blocks), -1,
                              dtype=torch.int32, device="cuda")
    block_id = 0
    for b in range(batch_size):
        n_blocks = (context_lens[b].item() + block_size - 1) // block_size
        for i in range(n_blocks):
            block_tables[b, i] = block_id
            block_id += 1

    return k_cache, v_cache, block_tables


def make_paged_kv_cache_int8(batch_size, context_lens, num_kv_heads, head_dim,
                             block_size, num_blocks):
    """Create paged INT8 KV cache with scales and block tables."""
    k_cache = torch.zeros(num_blocks, block_size, num_kv_heads * head_dim,
                          dtype=torch.int8, device="cuda")
    v_cache = torch.zeros(num_blocks, block_size, num_kv_heads * head_dim,
                          dtype=torch.int8, device="cuda")
    k_scale = torch.zeros(num_blocks, block_size, num_kv_heads,
                          dtype=torch.float32, device="cuda")
    v_scale = torch.zeros(num_blocks, block_size, num_kv_heads,
                          dtype=torch.float32, device="cuda")

    block_tables = torch.full((batch_size, num_blocks), -1,
                              dtype=torch.int32, device="cuda")
    block_id = 0
    for b in range(batch_size):
        n_blocks = (context_lens[b].item() + block_size - 1) // block_size
        for i in range(n_blocks):
            block_tables[b, i] = block_id
            block_id += 1

    for b in range(batch_size):
        ctx = context_lens[b].item()
        for pos in range(ctx):
            block_i = pos // block_size
            local_pos = pos % block_size
            blk = block_tables[b, block_i].item()
            for h in range(num_kv_heads):
                offset = h * head_dim
                # K
                data_k = torch.randn(head_dim, dtype=torch.float32, device="cuda") * 0.5
                scale_k = data_k.abs().max() / 127.0 + 1e-8
                k_cache[blk, local_pos, offset:offset + head_dim] = (data_k / scale_k).to(torch.int8)
                k_scale[blk, local_pos, h] = scale_k
                # V
                data_v = torch.randn(head_dim, dtype=torch.float32, device="cuda") * 0.5
                scale_v = data_v.abs().max() / 127.0 + 1e-8
                v_cache[blk, local_pos, offset:offset + head_dim] = (data_v / scale_v).to(torch.int8)
                v_scale[blk, local_pos, h] = scale_v

    return k_cache, v_cache, k_scale, v_scale, block_tables


def make_paged_kv_cache_fp8(batch_size, context_lens, num_kv_heads, head_dim,
                            block_size, num_blocks, format="fp8_e4m3"):
    """Create paged FP8 KV cache with scales and block tables."""
    if format == "fp8_e4m3":
        fp8_dtype = torch.float8_e4m3fn
    elif format == "fp8_e5m2":
        fp8_dtype = torch.float8_e5m2
    else:
        raise ValueError(f"Unknown FP8 format: {format}")

    k_cache = torch.zeros(num_blocks, block_size, num_kv_heads * head_dim,
                          dtype=fp8_dtype, device="cuda")
    v_cache = torch.zeros(num_blocks, block_size, num_kv_heads * head_dim,
                          dtype=fp8_dtype, device="cuda")
    k_scale = torch.zeros(num_blocks, block_size, num_kv_heads,
                          dtype=torch.float32, device="cuda")
    v_scale = torch.zeros(num_blocks, block_size, num_kv_heads,
                          dtype=torch.float32, device="cuda")

    block_tables = torch.full((batch_size, num_blocks), -1,
                              dtype=torch.int32, device="cuda")
    block_id = 0
    for b in range(batch_size):
        n_blocks = (context_lens[b].item() + block_size - 1) // block_size
        for i in range(n_blocks):
            block_tables[b, i] = block_id
            block_id += 1

    for b in range(batch_size):
        ctx = context_lens[b].item()
        for pos in range(ctx):
            block_i = pos // block_size
            local_pos = pos % block_size
            blk = block_tables[b, block_i].item()
            for h in range(num_kv_heads):
                offset = h * head_dim
                # K
                data_k = torch.randn(head_dim, dtype=torch.float32, device="cuda") * 0.5
                scale_k = data_k.abs().max() / 127.0 + 1e-8
                k_cache[blk, local_pos, offset:offset + head_dim] = torch.clamp(data_k / scale_k, -127, 127).to(fp8_dtype)
                k_scale[blk, local_pos, h] = scale_k
                # V
                data_v = torch.randn(head_dim, dtype=torch.float32, device="cuda") * 0.5
                scale_v = data_v.abs().max() / 127.0 + 1e-8
                v_cache[blk, local_pos, offset:offset + head_dim] = torch.clamp(data_v / scale_v, -127, 127).to(fp8_dtype)
                v_scale[blk, local_pos, h] = scale_v

    return k_cache, v_cache, k_scale, v_scale, block_tables


def make_contiguous_kv_cache(batch_size, max_context_len, num_kv_heads, head_dim,
                             context_lens, dtype=torch.float16):
    """Create contiguous (B, S, H, D) FP16/BF16 KV cache."""
    k_cache = torch.randn(batch_size, max_context_len, num_kv_heads, head_dim,
                          dtype=dtype, device="cuda") * 0.1
    v_cache = torch.randn(batch_size, max_context_len, num_kv_heads, head_dim,
                          dtype=dtype, device="cuda") * 0.1
    return k_cache, v_cache


# ─── Correctness Tests ───────────────────────────────────────────────────────


def check_correctness_paged_fp16(name, batch_size, context_lens_list,
                                 num_kv_heads, head_dim, block_size, dtype, atol):
    """Test FP16/BF16 paged path (no dequant)."""
    context_lens = torch.tensor(context_lens_list, dtype=torch.int32, device="cuda")
    total_ctx = sum(context_lens_list)
    num_blocks = (total_ctx + block_size - 1) // block_size + batch_size

    k_cache, v_cache, block_tables = make_paged_kv_cache_fp16(
        batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks, dtype)

    q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device="cuda") * 0.1
    scale = head_dim ** -0.5

    out_ref = reference_attention_manual(q, k_cache, v_cache, block_tables,
                                         context_lens, scale, block_size)
    out_fused = flash_decode_attention(q, k_cache, v_cache,
                                       block_tables=block_tables,
                                       context_lens=context_lens,
                                       softmax_scale=scale,
                                       block_size=block_size)

    max_err = (out_ref.float() - out_fused.float()).abs().max().item()
    passed = max_err < atol
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}: max_err={max_err:.6f} (atol={atol})")
    return {"name": name, "batch_size": batch_size, "context_lens": context_lens_list,
            "dtype": str(dtype), "max_err": max_err, "passed": passed}


def check_correctness_paged_int8(name, batch_size, context_lens_list,
                                 num_kv_heads, head_dim, block_size, dtype, atol):
    """Test INT8 paged path (fused dequant)."""
    context_lens = torch.tensor(context_lens_list, dtype=torch.int32, device="cuda")
    total_ctx = sum(context_lens_list)
    num_blocks = (total_ctx + block_size - 1) // block_size + batch_size

    k_cache, v_cache, k_scale, v_scale, block_tables = make_paged_kv_cache_int8(
        batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks)

    q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device="cuda") * 0.1
    scale = head_dim ** -0.5

    out_ref = reference_dequant_attention_manual(
        q, k_cache, v_cache, k_scale, v_scale, block_tables, context_lens,
        scale, block_size, num_kv_heads, head_dim)
    out_fused = flash_decode_attention(q, k_cache, v_cache,
                                       k_scale=k_scale, v_scale=v_scale,
                                       block_tables=block_tables,
                                       context_lens=context_lens,
                                       softmax_scale=scale,
                                       block_size=block_size)

    max_err = (out_ref.float() - out_fused.float()).abs().max().item()
    passed = max_err < atol
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}: max_err={max_err:.6f} (atol={atol})")
    return {"name": name, "batch_size": batch_size, "context_lens": context_lens_list,
            "dtype": str(dtype), "max_err": max_err, "passed": passed}


def check_correctness_paged_fp8(name, batch_size, context_lens_list,
                                num_kv_heads, head_dim, block_size, dtype, atol,
                                format="fp8_e4m3"):
    """Test FP8 paged path (fused dequant)."""
    context_lens = torch.tensor(context_lens_list, dtype=torch.int32, device="cuda")
    total_ctx = sum(context_lens_list)
    num_blocks = (total_ctx + block_size - 1) // block_size + batch_size

    k_cache, v_cache, k_scale, v_scale, block_tables = make_paged_kv_cache_fp8(
        batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks, format)

    q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device="cuda") * 0.1
    scale = head_dim ** -0.5

    out_ref = reference_dequant_attention_manual(
        q, k_cache, v_cache, k_scale, v_scale, block_tables, context_lens,
        scale, block_size, num_kv_heads, head_dim, quant_format=format)
    out_fused = flash_decode_attention(q, k_cache, v_cache,
                                       k_scale=k_scale, v_scale=v_scale,
                                       block_tables=block_tables,
                                       context_lens=context_lens,
                                       softmax_scale=scale,
                                       block_size=block_size)

    max_err = (out_ref.float() - out_fused.float()).abs().max().item()
    passed = max_err < atol
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}: max_err={max_err:.6f} (atol={atol})")
    return {"name": name, "batch_size": batch_size, "context_lens": context_lens_list,
            "dtype": str(dtype), "max_err": max_err, "passed": passed}


def check_correctness_contiguous(name, batch_size, context_lens_list,
                                 num_kv_heads, head_dim, dtype, atol):
    """Test contiguous (non-paged) FP16/BF16 path."""
    context_lens = torch.tensor(context_lens_list, dtype=torch.int32, device="cuda")
    max_ctx = max(context_lens_list)

    k_cache, v_cache = make_contiguous_kv_cache(
        batch_size, max_ctx, num_kv_heads, head_dim, context_lens, dtype)

    q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device="cuda") * 0.1
    scale = head_dim ** -0.5

    out_ref = reference_attention_contiguous(q, k_cache, v_cache,
                                              context_lens, scale)
    out_fused = flash_decode_attention(q, k_cache, v_cache,
                                       context_lens=context_lens,
                                       softmax_scale=scale)

    max_err = (out_ref.float() - out_fused.float()).abs().max().item()
    passed = max_err < atol
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}: max_err={max_err:.6f} (atol={atol})")
    return {"name": name, "batch_size": batch_size, "context_lens": context_lens_list,
            "dtype": str(dtype), "max_err": max_err, "passed": passed}


def test_correctness():
    print("=" * 60)
    print("Correctness Tests")
    print("=" * 60)

    num_kv_heads, head_dim, block_size = 8, 128, 256
    results = []

    configs = [
        ("Single seq", 1, [256]),
        ("Single seq long", 1, [1024]),
        ("Single seq very long", 1, [2048]),
        ("Batch=2", 2, [256, 512]),
        ("Batch=4 mixed", 4, [256, 512, 1024, 2048]),
        ("Batch=8", 8, [128, 256, 384, 512, 640, 768, 896, 1024]),
    ]

    # Group 1: FP16/BF16 Paged
    print("\n--- FP16/BF16 Paged (no dequant) ---")
    for name, bs, ctx in configs:
        for dt, atol in [(torch.float16, 0.05), (torch.bfloat16, 0.08)]:
            r = check_correctness_paged_fp16(
                f"{name} ({dt})", bs, ctx, num_kv_heads, head_dim, block_size, dt, atol)
            results.append(r)

    # Group 2: INT8 Paged (fused dequant)
    print("\n--- INT8 Paged (fused dequant) ---")
    for name, bs, ctx in configs:
        for dt, atol in [(torch.float16, 0.05), (torch.bfloat16, 0.08)]:
            r = check_correctness_paged_int8(
                f"{name} dequant ({dt})", bs, ctx, num_kv_heads, head_dim, block_size, dt, atol)
            results.append(r)

    # Group 2b: FP8 E4M3 Paged (fused dequant)
    print("\n--- FP8 E4M3 Paged (fused dequant) ---")
    for name, bs, ctx in configs:
        for dt, atol in [(torch.float16, 0.05), (torch.bfloat16, 0.08)]:
            r = check_correctness_paged_fp8(
                f"{name} fp8_e4m3 ({dt})", bs, ctx, num_kv_heads, head_dim, block_size, dt, atol, "fp8_e4m3")
            results.append(r)

    # Group 2c: FP8 E5M2 Paged (fused dequant)
    print("\n--- FP8 E5M2 Paged (fused dequant) ---")
    for name, bs, ctx in configs:
        for dt, atol in [(torch.float16, 0.05), (torch.bfloat16, 0.08)]:
            r = check_correctness_paged_fp8(
                f"{name} fp8_e5m2 ({dt})", bs, ctx, num_kv_heads, head_dim, block_size, dt, atol, "fp8_e5m2")
            results.append(r)

    # Group 3: Contiguous (non-paged)
    print("\n--- FP16/BF16 Contiguous (non-paged) ---")
    for name, bs, ctx in configs:
        for dt, atol in [(torch.float16, 0.05), (torch.bfloat16, 0.08)]:
            r = check_correctness_contiguous(
                f"{name} contiguous ({dt})", bs, ctx, num_kv_heads, head_dim, dt, atol)
            results.append(r)

    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    print(f"\nCorrectness: {passed}/{total} passed")
    return results


# ─── Performance Tests ───────────────────────────────────────────────────────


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
    print("\n" + "=" * 60)
    print("Performance Benchmarks")
    print("=" * 60)

    num_kv_heads, head_dim, block_size = 8, 128, 256
    batch_size = 1

    all_results = {}

    for fmt in ["int8", "fp8_e4m3", "fp8_e5m2"]:
        print(f"\n  --- {fmt.upper()} ---")
        results = []

        for ctx_len in [256, 512, 1024, 2048, 4096]:
            context_lens = torch.tensor([ctx_len], dtype=torch.int32, device="cuda")
            total_blocks = (ctx_len + block_size - 1) // block_size + 1
            dtype = torch.float16
            scale = head_dim ** -0.5

            # --- Fused single-pass ---
            if fmt == "int8":
                k8, v8, ks, vs, bt = make_paged_kv_cache_int8(
                    batch_size, context_lens, num_kv_heads, head_dim, block_size, total_blocks)
            else:
                k8, v8, ks, vs, bt = make_paged_kv_cache_fp8(
                    batch_size, context_lens, num_kv_heads, head_dim, block_size, total_blocks, fmt)
            q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device="cuda") * 0.1

            fn_fused = lambda: flash_decode_attention(
                q, k8, v8, k_scale=ks, v_scale=vs, block_tables=bt,
                context_lens=context_lens, softmax_scale=scale, block_size=block_size)
            t_fused = benchmark_fn(fn_fused)

            # --- Unfused: dequant + flash_decode (no dequant) ---
            from reference import dequant_int8, dequant_fp8
            if fmt == "int8":
                k_dequant = dequant_int8(k8, ks, num_kv_heads, head_dim)
                v_dequant = dequant_int8(v8, vs, num_kv_heads, head_dim)
            else:
                k_dequant = dequant_fp8(k8, ks, num_kv_heads, head_dim)
                v_dequant = dequant_fp8(v8, vs, num_kv_heads, head_dim)
            num_blks = k8.shape[0]
            k_fp = k_dequant.view(num_blks, block_size, num_kv_heads, head_dim).to(dtype)
            v_fp = v_dequant.view(num_blks, block_size, num_kv_heads, head_dim).to(dtype)

            fn_unfused = lambda: flash_decode_attention(
                q, k_fp, v_fp, block_tables=bt, context_lens=context_lens,
                softmax_scale=scale, block_size=block_size)
            t_unfused = benchmark_fn(fn_unfused)

            # --- Two-pass (existing fused kernel) ---
            t_twopass = None
            if fmt == "int8":
                try:
                    from fused_dequant_attention.fused_kernel import fused_dequant_attention
                    fn_twopass = lambda: fused_dequant_attention(
                        q, k8, v8, ks, vs, bt, context_lens, scale, block_size)
                    t_twopass = benchmark_fn(fn_twopass)
                except Exception:
                    t_twopass = None
            else:
                try:
                    from fused_dequant_attention.fused_kernel import fused_dequant_attention_fp8
                    fn_twopass = lambda: fused_dequant_attention_fp8(
                        q, k8, v8, ks, vs, bt, context_lens, scale, block_size, format=fmt)
                    t_twopass = benchmark_fn(fn_twopass)
                except Exception:
                    t_twopass = None

            speedup_fused_vs_unfused = t_unfused / t_fused if t_fused > 0 else float('inf')
            r = {
                "ctx_len": ctx_len,
                "fused_ms": t_fused,
                "unfused_ms": t_unfused,
                "twopass_ms": t_twopass,
                "speedup_fused_vs_unfused": speedup_fused_vs_unfused,
            }
            results.append(r)

            twopass_str = f"{t_twopass:.4f}" if t_twopass else "N/A"
            print(f"  ctx={ctx_len:>5}: fused={t_fused:.4f}ms  unfused={t_unfused:.4f}ms  "
                  f"twopass={twopass_str}ms  speedup={speedup_fused_vs_unfused:.2f}x")

        all_results[fmt] = results

    return all_results


# ─── Bandwidth Analysis ─────────────────────────────────────────────────────


def test_bandwidth():
    print("\n" + "=" * 60)
    print("HBM Bandwidth Analysis (INT8/FP8, bf16)")
    print("=" * 60)

    num_kv_heads, head_dim = 8, 128
    D = num_kv_heads * head_dim

    results = []
    for ctx_len in [256, 1024, 4096, 8192]:
        # Unfused: read INT8 K+V + scales, write FP16 intermediate, read FP16 K+V, write output
        unfused_read = ctx_len * D * 1 * 2 + ctx_len * num_kv_heads * 4 * 2  # INT8 data + scales
        unfused_read += ctx_len * D * 2 * 2  # read FP16 intermediate for attention
        unfused_write = ctx_len * D * 2 * 2  # write FP16 intermediate

        # Fused single-pass: read INT8 K+V + scales once, write output
        fused_read = ctx_len * D * 1 * 2 + ctx_len * num_kv_heads * 4 * 2  # INT8 data + scales
        fused_write = D * 2  # final FP16 output (one head at a time, but batch=1)

        # Fused two-pass: read INT8 K+V + scales twice, write score buf + output
        twopass_read = fused_read * 2
        twopass_write = ctx_len * 4 + D * 2  # score buffer + output

        read_save = 1.0 - fused_read / unfused_read if unfused_read > 0 else 0
        write_save = 1.0 - fused_write / unfused_write if unfused_write > 0 else 0

        results.append({
            "ctx": ctx_len,
            "unfused_read_kb": unfused_read / 1024,
            "fused_read_kb": fused_read / 1024,
            "read_save": read_save,
            "unfused_write_kb": unfused_write / 1024,
            "fused_write_kb": fused_write / 1024,
            "write_save": write_save,
        })

        print(f"  ctx={ctx_len:>5}: read {unfused_read/1024:.0f}KB -> {fused_read/1024:.0f}KB "
              f"(save {read_save:.0%})  write {unfused_write/1024:.0f}KB -> {fused_write/1024:.0f}KB "
              f"(save {write_save:.0%})")

    return results


# ─── Report Generation ──────────────────────────────────────────────────────


def generate_report(correctness_results, benchmark_results, bandwidth_results):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    triton_ver = triton.__version__
    torch_ver = torch.__version__

    passed = sum(1 for r in correctness_results if r["passed"])
    total = len(correctness_results)
    max_err = max((r["max_err"] for r in correctness_results), default=0)

    report = f"""# Flash Decode Attention — 测试报告

> 生成时间: {ts}
> GPU: {gpu_name}
> Triton: {triton_ver} | PyTorch: {torch_ver}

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

- 测试用例数: {total}
- 通过: {passed}/{total}
- 最大误差: {max_err:.6f}

| 配置 | batch | context_lens | dtype | 最大误差 | 结果 |
|------|-------|-------------|-------|---------|------|
"""

    for r in correctness_results:
        status = "PASS" if r["passed"] else "FAIL"
        ctx_str = str(r["context_lens"])
        dtype_short = "bf16" if "bfloat" in r["dtype"] else "fp16"
        report += f"| {r['name'].split(' (')[0]} | {r['batch_size']} | {ctx_str} | {dtype_short} | {r['max_err']:.6f} | {status} |\n"

    report += f"""
## 4. 性能测试结果

### Fused (单遍) vs Unfused (dequant + flash_decode) — batch_size=1, fp16
"""

    fmt_labels = {"int8": "INT8", "fp8_e4m3": "FP8 E4M3", "fp8_e5m2": "FP8 E5M2"}
    for fmt, label in fmt_labels.items():
        report += f"""
#### {label}

| Context Length | Fused (ms) | Unfused (ms) | Speedup |
|---------------|-----------|-------------|---------|
"""
        for r in benchmark_results.get(fmt, []):
            report += f"| {r['ctx_len']} | {r['fused_ms']:.4f} | {r['unfused_ms']:.4f} | **{r['speedup_fused_vs_unfused']:.2f}x** |\n"

    report += """
### Single-Pass vs Two-Pass 对比 (INT8)

| Context Length | Single-Pass (ms) | Two-Pass (ms) |
|---------------|-----------------|---------------|
"""

    for r in benchmark_results.get("int8", []):
        twopass = f"{r['twopass_ms']:.4f}" if r['twopass_ms'] else "N/A"
        report += f"| {r['ctx_len']} | {r['fused_ms']:.4f} | {twopass} |\n"

    report += f"""
## 5. HBM 带宽分析 (INT8/FP8, bf16)

| Context | Unfused 读 (KB) | Fused 读 (KB) | 读节省 | Unfused 写 (KB) | Fused 写 (KB) | 写节省 |
|---------|----------------|--------------|--------|----------------|--------------|--------|
"""

    for r in bandwidth_results:
        report += (f"| {r['ctx']} | {r['unfused_read_kb']:.1f} | {r['fused_read_kb']:.1f} | "
                   f"{r['read_save']:.0%} | {r['unfused_write_kb']:.1f} | {r['fused_write_kb']:.1f} | "
                   f"{r['write_save']:.0%} |\n")

    report += """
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
"""

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nReport generated: {report_path}")


# ─── Main ───────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    print("Flash Decode Attention — Test Suite")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Triton: {triton.__version__} | PyTorch: {torch.__version__}")

    correctness_results = test_correctness()
    benchmark_results = test_benchmark()
    bandwidth_results = test_bandwidth()
    generate_report(correctness_results, benchmark_results, bandwidth_results)
