import torch
import triton
import gc
from reference import rms_norm_reference, add_rms_norm_reference
from fused_kernel import rms_norm, add_rms_norm

DEVICE = "cuda"


def make_test_data(N, hidden_size, dtype):
    x = torch.randn(N, hidden_size, dtype=dtype, device=DEVICE)
    residual = torch.randn(N, hidden_size, dtype=dtype, device=DEVICE)
    weight = torch.randn(hidden_size, device=DEVICE).abs() + 0.5
    return x, residual, weight


# ============================================================
# Correctness Tests
# ============================================================

def check_correctness(variant, name, N, hidden_size, dtype, atol):
    x, residual, weight = make_test_data(N, hidden_size, dtype)

    if variant == "rms_norm":
        out_ref = rms_norm_reference(x, weight)
        out_fused = rms_norm(x, weight)
        err = (out_ref - out_fused).abs().max().item()
        ok = err <= atol
    else:
        out_ref, res_ref = add_rms_norm_reference(x.clone(), residual.clone(), weight)
        out_fused, res_fused = add_rms_norm(x, residual, weight)
        out_err = (out_ref - out_fused).abs().max().item()
        res_err = (res_ref - res_fused).abs().max().item()
        err = max(out_err, res_err)
        ok = out_err <= atol and res_err <= atol

    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {variant} {name}: N={N:>4}, hidden={hidden_size:>5}, "
          f"dtype={str(dtype):>14}, err={err:.6f}")

    return {
        "variant": variant, "name": name, "N": N,
        "hidden_size": hidden_size, "dtype": str(dtype),
        "err": err, "passed": ok,
    }


def test_correctness():
    print("=" * 70)
    print("Correctness Tests")
    print("=" * 70)

    configs = [
        ("hidden=64", 64),
        ("hidden=128", 128),
        ("hidden=256", 256),
        ("hidden=512", 512),
        ("hidden=1024", 1024),
        ("hidden=2048", 2048),
        ("hidden=4096", 4096),
    ]

    results = []
    for name, hs in configs:
        for dtype, atol in [(torch.bfloat16, 0.1), (torch.float16, 0.02), (torch.float32, 1e-4)]:
            for N in [1, 16, 64, 256]:
                for variant in ["rms_norm", "add_rms_norm"]:
                    r = check_correctness(variant, name, N, hs, dtype, atol)
                    results.append(r)

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    print(f"\n  Result: {passed}/{total} passed\n")
    return results


# ============================================================
# Actual Peak Memory Profiling
# ============================================================

def analyze_memory_usage(batch_sizes=None, hidden_sizes=None):
    """
    Compare unfused (PyTorch reference) vs fused (Triton kernel) peak memory usage.
    """
    if batch_sizes is None:
        batch_sizes = [1, 4, 8, 16]
    if hidden_sizes is None:
        hidden_sizes = [128, 1024, 4096]

    dtype = torch.bfloat16

    print("=" * 100)
    print("Actual Peak Memory Profiling (Unfused vs Fused)")
    print(f"dtype={dtype}")
    print("=" * 100)

    header = f"{'Batch':>5} | {'Hidden':>7} | {'Variant':>14} | {'Unfused Peak(MB)':>16} | {'Fused Peak(MB)':>14} | {'Mem Saved(MB)':>13} | {'Saved %':>8}"
    print(header)
    print("-" * 100)

    for batch_size in batch_sizes:
        for hidden_size in hidden_sizes:
            for variant in ["rms_norm", "add_rms_norm"]:
                try:
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()

                    x, residual, weight = make_test_data(batch_size, hidden_size, dtype)
                    torch.cuda.synchronize()

                    # Measure unfused peak memory
                    torch.cuda.reset_peak_memory_stats()
                    if variant == "rms_norm":
                        _ = rms_norm_reference(x, weight)
                    else:
                        _ = add_rms_norm_reference(x, residual, weight)
                    torch.cuda.synchronize()
                    unfused_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)

                    del _
                    torch.cuda.empty_cache()

                    # Measure fused peak memory
                    torch.cuda.reset_peak_memory_stats()
                    if variant == "rms_norm":
                        _ = rms_norm(x, weight)
                    else:
                        _ = add_rms_norm(x, residual, weight)
                    torch.cuda.synchronize()
                    fused_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)

                    del _
                    torch.cuda.empty_cache()

                    mem_saved = unfused_peak - fused_peak
                    saved_pct = (mem_saved / unfused_peak) * 100 if unfused_peak > 0 else 0

                    print(f"{batch_size:>5} | {hidden_size:>7} | {variant:>14} | {unfused_peak:>16.2f} | {fused_peak:>14.2f} | {mem_saved:>13.2f} | {saved_pct:>7.1f}%")

                    del x, residual, weight
                    torch.cuda.empty_cache()

                except torch.cuda.OutOfMemoryError:
                    print(f"{batch_size:>5} | {hidden_size:>7} | {variant:>14} | {'OOM':>16} | {'OOM':>14} | {'N/A':>13} | {'N/A':>8}")
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"{batch_size:>5} | {hidden_size:>7} | {variant:>14} | {'Error':>16} | {'Error':>14} | {'N/A':>13} | {'N/A':>8}")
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
