import torch
import triton
import gc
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


# ================= Actual Peak Memory Profiling =================

def analyze_memory_usage(batch_sizes=None, context_lengths=None):
    """
    Run Unfused and Fused kernels and compare actual peak GPU memory usage.
    """
    if batch_sizes is None:
        batch_sizes = [1, 2, 4]
    if context_lengths is None:
        context_lengths = [256, 512, 1024, 2048]

    num_heads, head_dim, key_bits, value_bits = 4, 128, 3, 2
    dtype = torch.bfloat16

    print("=" * 100)
    print("Actual Peak Memory Profiling (Unfused vs Fused)")
    print(f"Fixed: num_heads={num_heads}, head_dim={head_dim}, key_bits={key_bits}, value_bits={value_bits}, dtype=bf16")
    print("=" * 100)

    header = f"{'Batch':>5} | {'Ctx Len':>8} | {'Unfused Peak(MB)':>16} | {'Fused Peak(MB)':>14} | {'Mem Saved(MB)':>13} | {'Saved %':>8}"
    print(header)
    print("-" * 100)

    for batch_size in batch_sizes:
        for ctx_len in context_lengths:
            try:
                # 1. Clean up and prepare test data
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                torch.manual_seed(42)
                data = make_test_data(
                    batch_size, num_heads, ctx_len, head_dim,
                    key_bits=key_bits, value_bits=value_bits, group_size=32,
                    device=DEVICE, dtype=dtype, seed=42,
                )

                # 2. Measure Unfused peak memory (PyTorch reference, multi-step)
                torch.cuda.reset_peak_memory_stats()
                _ = reference_fused_decode(
                    data["query"], data["Pi"], data["S"], data["centroids"],
                    data["mse_packed"], data["qjl_signs"],
                    data["norms"], data["residual_norms"],
                    data["v_packed"], data["v_scales"], data["v_zeros"],
                    data["v_bits"], data["mse_bits"],
                    data["qjl_scale"], data["sm_scale"], head_dim, data["group_size"],
                )
                torch.cuda.synchronize()
                unfused_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)

                del _
                torch.cuda.empty_cache()

                # 3. Measure Fused peak memory (Triton single-kernel)
                torch.cuda.reset_peak_memory_stats()
                _ = turboquant_fused_decode(
                    data["query"], data["Pi"], data["S"], data["centroids"],
                    data["mse_packed"], data["qjl_signs"],
                    data["norms"], data["residual_norms"],
                    data["v_unpacked"], data["v_scales"], data["v_zeros"],
                    data["mse_bits"], data["qjl_scale"], data["sm_scale"],
                    group_size=data["group_size"],
                )
                torch.cuda.synchronize()
                fused_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)

                del _
                torch.cuda.empty_cache()

                # 4. Compute and print results
                mem_saved = unfused_peak - fused_peak
                saved_pct = (mem_saved / unfused_peak) * 100 if unfused_peak > 0 else 0

                print(f"{batch_size:>5} | {ctx_len:>8} | {unfused_peak:>16.2f} | {fused_peak:>14.2f} | {mem_saved:>13.2f} | {saved_pct:>7.1f}%")

                # Release data before next iteration
                del data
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

    # 1. Correctness tests (optional)
    # test_correctness()

    # 2. Actual memory analysis (verifies Triton kernel eliminates intermediate tensor allocations)
    analyze_memory_usage(
        batch_sizes=[1, 2, 4],
        context_lengths=[256, 512, 1024, 2048],
    )
