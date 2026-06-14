import torch
import triton
import os
import gc
from reference import reference_dequant_attention, reference_dequant_attention_manual
from fused_kernel import fused_dequant_attention, fused_dequant_attention_fp8

DEVICE = "cuda"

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
    
    block_tables = torch.full((batch_size, num_blocks), -1, dtype=torch.int32, device=DEVICE)
    block_counter = 0

    for b in range(batch_size):
        ctx_len = context_lens[b].item()
        num_needed_blocks = (ctx_len + block_size - 1) // block_size
        for i in range(num_needed_blocks):
            block_tables[b, i] = block_counter
            block_counter += 1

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
                    k_data = torch.randn(head_dim, device=DEVICE) * 0.5
                    v_data = torch.randn(head_dim, device=DEVICE) * 0.5

                    k_s = k_data.abs().max() / 127.0 + 1e-8
                    v_s = v_data.abs().max() / 127.0 + 1e-8

                    if quant_format == "int8":
                        k_int8 = (k_data / k_s).to(torch.int8)
                        v_int8 = (v_data / v_s).to(torch.int8)
                    else:
                        k_int8 = torch.clamp(k_data / k_s, -127, 127).to(cache_dtype)
                        v_int8 = torch.clamp(v_data / v_s, -127, 127).to(cache_dtype)

                    offset = h * head_dim
                    k_cache[blk, p, offset:offset + head_dim] = k_int8
                    v_cache[blk, p, offset:offset + head_dim] = v_int8
                    k_scale[blk, p, h] = k_s
                    v_scale[blk, p, h] = v_s

    return k_cache, v_cache, k_scale, v_scale, block_tables

def check_correctness(name, batch_size, context_lens_list, num_kv_heads, head_dim, block_size, dtype, atol, quant_format="int8"):
    context_lens = torch.tensor(context_lens_list, dtype=torch.int32, device=DEVICE)
    num_blocks_needed = sum((cl + block_size - 1) // block_size for cl in context_lens_list)
    num_blocks = num_blocks_needed + 4  
    k_cache, v_cache, k_scale, v_scale, block_tables = make_paged_kv_cache(
        batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks, quant_format
    )

    q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device=DEVICE)
    softmax_scale = head_dim ** -0.5

    ref_out = reference_dequant_attention_manual(
        q, k_cache, v_cache, k_scale, v_scale,
        block_tables, context_lens, softmax_scale,
        block_size, num_kv_heads, head_dim, quant_format,
    )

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
        ("Batch=4 mixed", 4, [256, 512, 1024, 2048]),
    ]

    print("\n--- INT8 ---")
    for name, bs, ctx_list in configs:
        for dtype, atol in [(torch.bfloat16, 0.08), (torch.float16, 0.05)]:
            r = check_correctness(name, bs, ctx_list, num_kv_heads, head_dim, block_size, dtype, atol, "int8")
            results.append(r)

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    print(f"\n  Result: {passed}/{total} passed\n")
    return results

# ================= 核心修改部分：真实 Peak Memory Profiling =================

def analyze_memory_usage(batch_sizes=None, context_lengths=None):
    """
    实际运行 Unfused 和 Fused 内核，对比真实的峰值显存占用 (Peak Memory)。
    """
    if batch_sizes is None:
        batch_sizes = [1, 4]
    if context_lengths is None:
        context_lengths = [512, 1024, 2048] 

    num_kv_heads, head_dim, block_size = 8, 128, 256
    quant_format = "int8"

    print("=" * 100)
    print("Actual Peak Memory Profiling (Unfused vs Fused)")
    print(f"Fixed: num_kv_heads={num_kv_heads}, head_dim={head_dim}, block_size={block_size}, dtype=bf16")
    print("=" * 100)

    header = f"{'Batch':>5} | {'Ctx Len':>8} | {'Unfused Peak(MB)':>16} | {'Fused Peak(MB)':>14} | {'Mem Saved(MB)':>13} | {'Saved %':>8}"
    print(header)
    print("-" * 100)

    for batch_size in batch_sizes:
        for ctx_len in context_lengths:
            context_lens = torch.full((batch_size,), ctx_len, dtype=torch.int32, device=DEVICE)
            max_blocks_per_seq = (ctx_len + block_size - 1) // block_size
            num_blocks = batch_size * max_blocks_per_seq + 4
            
            try:
                # 1. 清理显存并准备基础数据 (KV Cache + Q)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                
                k_cache, v_cache, k_scale, v_scale, block_tables = make_paged_kv_cache(
                    batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks, quant_format
                )
                q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=DEVICE)
                softmax_scale = head_dim ** -0.5
                
                torch.cuda.synchronize()
                base_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
                
                # 2. 测量 Unfused 峰值显存 (Dequant + FlashAttn)
                torch.cuda.reset_peak_memory_stats()
                try:
                    _ = reference_dequant_attention(
                        q, k_cache, v_cache, k_scale, v_scale,
                        block_tables, context_lens, softmax_scale,
                        block_size, num_kv_heads, head_dim, quant_format
                    )
                except ImportError:
                    # Fallback if flash_attn is missing
                    _ = reference_dequant_attention_manual(
                        q, k_cache, v_cache, k_scale, v_scale,
                        block_tables, context_lens, softmax_scale,
                        block_size, num_kv_heads, head_dim, quant_format
                    )
                torch.cuda.synchronize()
                unfused_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
                
                del _
                torch.cuda.empty_cache()
                
                # 3. 测量 Fused 峰值显存 (Triton 1-Pass)
                torch.cuda.reset_peak_memory_stats()
                _ = fused_dequant_attention(
                    q, k_cache, v_cache, k_scale, v_scale,
                    block_tables, context_lens, softmax_scale,
                    block_size
                )
                torch.cuda.synchronize()
                fused_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
                
                del _
                torch.cuda.empty_cache()
                
                # 4. 计算并打印结果
                mem_saved = unfused_peak - fused_peak
                saved_pct = (mem_saved / unfused_peak) * 100 if unfused_peak > 0 else 0
                
                print(f"{batch_size:>5} | {ctx_len:>8} | {unfused_peak:>16.2f} | {fused_peak:>14.2f} | {mem_saved:>13.2f} | {saved_pct:>7.1f}%")
                
                # 释放 cache 以便下一次循环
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
    
    # 1. 正确性测试 (可选)
    # test_correctness()

    # 2. 实际显存分析 (重点验证 Fused 是否消除了中间 Tensor 分配)
    analyze_memory_usage(
        batch_sizes=[1, 4],
        context_lengths=[512, 1024, 2048]
    )