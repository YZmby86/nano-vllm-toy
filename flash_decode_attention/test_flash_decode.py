import gc
import torch
import triton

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


# ================= Memory Profiling =================

def analyze_memory_usage(batch_sizes=None, context_lengths=None):
    """
    Run Unfused and Fused kernels and compare actual peak memory usage.
    """
    if batch_sizes is None:
        batch_sizes = [1]
    if context_lengths is None:
        context_lengths = [512, 1024, 2048]

    num_kv_heads, head_dim, block_size = 8, 128, 256

    print("=" * 100)
    print("Actual Peak Memory Profiling (Unfused vs Fused)")
    print(f"Fixed: num_kv_heads={num_kv_heads}, head_dim={head_dim}, block_size={block_size}, dtype=bf16, INT8 quant")
    print("=" * 100)

    header = f"{'Batch':>5} | {'Ctx Len':>8} | {'Unfused Peak(MB)':>16} | {'Fused Peak(MB)':>14} | {'Mem Saved(MB)':>13} | {'Saved %':>8}"
    print(header)
    print("-" * 100)

    for batch_size in batch_sizes:
        for ctx_len in context_lengths:
            context_lens = torch.full((batch_size,), ctx_len, dtype=torch.int32, device="cuda")
            max_blocks_per_seq = (ctx_len + block_size - 1) // block_size
            num_blocks = batch_size * max_blocks_per_seq + 4

            try:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                k_cache, v_cache, k_scale, v_scale, block_tables = make_paged_kv_cache_int8(
                    batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks)
                q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.1
                softmax_scale = head_dim ** -0.5

                torch.cuda.synchronize()

                # 1. Unfused: reference manual dequant + attention
                torch.cuda.reset_peak_memory_stats()
                _ = reference_dequant_attention_manual(
                    q, k_cache, v_cache, k_scale, v_scale,
                    block_tables, context_lens, softmax_scale,
                    block_size, num_kv_heads, head_dim)
                torch.cuda.synchronize()
                unfused_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)

                del _
                torch.cuda.empty_cache()

                # 2. Fused: flash_decode_attention with INT8 dequant
                torch.cuda.reset_peak_memory_stats()
                _ = flash_decode_attention(
                    q, k_cache, v_cache,
                    k_scale=k_scale, v_scale=v_scale,
                    block_tables=block_tables,
                    context_lens=context_lens,
                    softmax_scale=softmax_scale,
                    block_size=block_size)
                torch.cuda.synchronize()
                fused_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)

                del _
                torch.cuda.empty_cache()

                # 3. Print results
                mem_saved = unfused_peak - fused_peak
                saved_pct = (mem_saved / unfused_peak) * 100 if unfused_peak > 0 else 0

                print(f"{batch_size:>5} | {ctx_len:>8} | {unfused_peak:>16.2f} | {fused_peak:>14.2f} | {mem_saved:>13.2f} | {saved_pct:>7.1f}%")

                del k_cache, v_cache, k_scale, v_scale, block_tables, q
                torch.cuda.empty_cache()

            except torch.cuda.OutOfMemoryError:
                print(f"{batch_size:>5} | {ctx_len:>8} | {'OOM':>16} | {'OOM':>14} | {'N/A':>13} | {'N/A':>8}")
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"{batch_size:>5} | {ctx_len:>8} | {'Error':>16} | {'Error':>14} | {'N/A':>13} | {'N/A':>8}")
                print(f"  -> Details: {str(e)}")
                torch.cuda.empty_cache()

    print("-" * 100)
    print("Done.")


if __name__ == "__main__":
    print(f"Triton: {triton.__version__} | PyTorch: {torch.__version__} | GPU: {torch.cuda.get_device_name()}\n")

    # test_correctness()

    analyze_memory_usage(
        batch_sizes=[1, 4],
        context_lengths=[512, 1024, 2048]
    )
