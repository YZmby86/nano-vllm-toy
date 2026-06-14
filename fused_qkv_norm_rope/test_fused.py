import torch
import triton
import gc
from reference import reference_fused_qkv_norm_rope
from fused_kernel_v0 import fused_qkv_norm_rope

DEVICE = "cuda"


def make_cos_sin_cache(max_pos: int, head_dim: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float, device=DEVICE) / head_dim))
    t = torch.arange(max_pos, dtype=torch.float, device=DEVICE)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
    return cache


def make_test_data(N, num_heads, num_kv_heads, head_dim, dtype, max_pos=131072):
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    qkv = torch.randn(N, q_size + 2 * kv_size, dtype=dtype, device=DEVICE)
    positions = torch.randint(0, max_pos, (N,), device=DEVICE).to(torch.int32)
    cos_sin_cache = make_cos_sin_cache(max_pos, head_dim)
    q_norm_weight = torch.randn(head_dim, device=DEVICE).abs() + 0.5
    k_norm_weight = torch.randn(head_dim, device=DEVICE).abs() + 0.5
    return qkv, positions, cos_sin_cache, q_norm_weight, k_norm_weight


# ============================================================
# Correctness Tests
# ============================================================

def check_correctness(name, N, num_heads, num_kv_heads, head_dim, dtype, atol):
    qkv, positions, cos_sin_cache, q_norm_w, k_norm_w = make_test_data(
        N, num_heads, num_kv_heads, head_dim, dtype
    )
    q_ref, k_ref, v_ref = reference_fused_qkv_norm_rope(
        qkv, positions, cos_sin_cache, q_norm_w, k_norm_w,
        num_heads, num_kv_heads, head_dim,
    )
    q_fused, k_fused, v_fused = fused_qkv_norm_rope(
        qkv, positions, cos_sin_cache, q_norm_w, k_norm_w,
        num_heads, num_kv_heads, head_dim,
    )

    q_err = (q_ref - q_fused).abs().max().item()
    k_err = (k_ref - k_fused).abs().max().item()
    v_err = (v_ref - v_fused).abs().max().item()
    q_ok = q_err <= atol
    k_ok = k_err <= atol
    v_ok = v_err <= atol
    passed = q_ok and k_ok and v_ok

    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}: N={N:>4}, dtype={str(dtype):>14}, "
          f"q_err={q_err:.6f}, k_err={k_err:.6f}, v_err={v_err:.6f}")

    return {
        "name": name, "N": N, "dtype": str(dtype),
        "q_err": q_err, "k_err": k_err, "v_err": v_err,
        "passed": passed,
    }


def test_correctness():
    print("=" * 70)
    print("Correctness Tests")
    print("=" * 70)

    configs = [
        ("Qwen3-0.6B (16Q/8KV/128d)", 16, 8, 128),
        ("Qwen3-1.7B (16Q/8KV/128d)", 16, 8, 128),
        ("MHA (8Q/8KV/128d)", 8, 8, 128),
        ("MQA (16Q/1KV/128d)", 16, 1, 128),
        ("head_dim=64 (16Q/8KV/64d)", 16, 8, 64),
        ("head_dim=256 (16Q/8KV/256d)", 16, 8, 256),
    ]

    results = []
    for name, nh, nkh, hd in configs:
        for dtype, atol in [(torch.bfloat16, 0.1), (torch.float16, 0.02), (torch.float32, 1e-4)]:
            for N in [1, 16, 64]:
                r = check_correctness(name, N, nh, nkh, hd, dtype, atol)
                results.append(r)

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    print(f"\n  Result: {passed}/{total} passed\n")
    return results


# ============================================================
# Actual Peak Memory Profiling
# ============================================================

def analyze_memory_usage(batch_sizes=None, context_lengths=None):
    """
    Run unfused (reference) and fused kernels, compare real peak memory usage.
    Config: Qwen3-0.6B-like: num_heads=16, num_kv_heads=8, head_dim=128, bf16.
    """
    if batch_sizes is None:
        batch_sizes = [1, 4, 8, 16]
    if context_lengths is None:
        context_lengths = [1, 4, 16, 64, 256, 1024]

    num_heads, num_kv_heads, head_dim = 16, 8, 128

    print("=" * 100)
    print("Actual Peak Memory Profiling (Unfused vs Fused)")
    print(f"Fixed: num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}, dtype=bf16")
    print("=" * 100)

    header = f"{'Batch':>5} | {'N':>6} | {'Unfused Peak(MB)':>16} | {'Fused Peak(MB)':>14} | {'Mem Saved(MB)':>13} | {'Saved %':>8}"
    print(header)
    print("-" * 100)

    for batch_size in batch_sizes:
        for N in context_lengths:
            N_total = batch_size * N

            try:
                # 1. Clean up and prepare
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                qkv, positions, cos_sin_cache, q_norm_w, k_norm_w = make_test_data(
                    N_total, num_heads, num_kv_heads, head_dim, torch.bfloat16
                )

                torch.cuda.synchronize()
                _base_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)

                # 2. Measure unfused peak memory
                torch.cuda.reset_peak_memory_stats()
                _ = reference_fused_qkv_norm_rope(
                    qkv, positions, cos_sin_cache, q_norm_w, k_norm_w,
                    num_heads, num_kv_heads, head_dim,
                )
                torch.cuda.synchronize()
                unfused_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)

                del _
                torch.cuda.empty_cache()

                # 3. Measure fused peak memory
                torch.cuda.reset_peak_memory_stats()
                _ = fused_qkv_norm_rope(
                    qkv, positions, cos_sin_cache, q_norm_w, k_norm_w,
                    num_heads, num_kv_heads, head_dim,
                )
                torch.cuda.synchronize()
                fused_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)

                del _
                torch.cuda.empty_cache()

                # 4. Compute and print results
                mem_saved = unfused_peak - fused_peak
                saved_pct = (mem_saved / unfused_peak) * 100 if unfused_peak > 0 else 0

                print(f"{batch_size:>5} | {N:>6} | {unfused_peak:>16.2f} | {fused_peak:>14.2f} | {mem_saved:>13.2f} | {saved_pct:>7.1f}%")

                # Release data for next iteration
                del qkv, positions, cos_sin_cache, q_norm_w, k_norm_w
                torch.cuda.empty_cache()

            except torch.cuda.OutOfMemoryError:
                print(f"{batch_size:>5} | {N:>6} | {'OOM':>16} | {'OOM':>14} | {'N/A':>13} | {'N/A':>8}")
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"{batch_size:>5} | {N:>6} | {'Error':>16} | {'Error':>14} | {'N/A':>13} | {'N/A':>8}")
                print(f"  -> Details: {str(e)}")
                torch.cuda.empty_cache()

    print("-" * 100)
    print("Done.")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print(f"Triton: {triton.__version__} | PyTorch: {torch.__version__} | GPU: {torch.cuda.get_device_name()}\n")

    # test_correctness()
    analyze_memory_usage()
