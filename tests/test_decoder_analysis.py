#!/usr/bin/env python3
"""
Decoder phase performance analysis test script.

This script measures the time taken for different phases of the decoding process
with and without quantization, focusing on identifying the bottlenecks caused
by KV cache quantization.
"""

import time
import torch
import torch.nn.functional as F
from nanovllm import LLM, SamplingParams
from nanovllm.layers.kv_quant import dequant_kvcache, dequant_kvcache_fp8
from nanovllm.layers.attention import Attention


def run_detailed_decode_analysis(model_path, kv_quant, prompt_length=64, max_tokens=64, num_runs=10):
    """
    Run detailed analysis of the decode phase with different quantization settings.
    """
    print(f"\n{'='*60}")
    print(f"Analysis: {kv_quant} quantization")
    print(f"{'='*60}")

    # Initialize LLM
    llm = LLM(
        model_path,
        enforce_eager=True,
        tensor_parallel_size=1,
        kv_quant=kv_quant
    )

    # Generate prompts
    prompt = "Hello, world! " * (prompt_length // 14)  # ~64 chars
    sampling_params = SamplingParams(temperature=0.1, max_tokens=max_tokens)

    # Warm up
    print("Warming up...")
    for _ in range(3):
        llm.generate([prompt], sampling_params, use_tqdm=False)

    # Detailed phase timing analysis
    print(f"Running {num_runs} detailed decode runs...")

    total_decode_times = []
    dequant_times = []
    flash_attn_times = []
    other_times = []

    # Hook into the dequantization function
    original_dequant_int8 = None
    original_dequant_fp8 = None

    if kv_quant == 'int8':
        # Hook dequantization
        original_dequant_int8 = dequant_kvcache
        dequant_start = None

        def timed_dequant_int8(*args, **kwargs):
            nonlocal dequant_start
            dequant_start = time.time()
            result = original_dequant_int8(*args, **kwargs)
            dequant_times.append(time.time() - dequant_start)
            return result

        from nanovllm.layers import kv_quant
        kv_quant.dequant_kvcache = timed_dequant_int8
    elif kv_quant in ['fp8_e4m3', 'fp8_e5m2']:
        original_dequant_fp8 = dequant_kvcache_fp8
        dequant_start = None

        def timed_dequant_fp8(*args, **kwargs):
            nonlocal dequant_start
            dequant_start = time.time()
            result = original_dequant_fp8(*args, **kwargs)
            dequant_times.append(time.time() - dequant_start)
            return result

        from nanovllm.layers import kv_quant
        kv_quant.dequant_kvcache_fp8 = timed_dequant_fp8

    # Run test with detailed timing
    for i in range(num_runs):
        start_time = time.time()
        outputs = llm.generate([prompt], sampling_params, use_tqdm=False)
        total_decode = time.time() - start_time

        total_decode_times.append(total_decode)

        # Estimate other phases time
        if dequant_times:
            # Assume all other phases except dequantization
            estimated_other = total_decode - sum(dequant_times[-1:])
            other_times.append(estimated_other)

    # Calculate statistics
    avg_total = sum(total_decode_times) / num_runs
    avg_dequant = sum(dequant_times) / num_runs if dequant_times else 0
    avg_other = sum(other_times) / num_runs if other_times else (avg_total - avg_dequant)

    print(f"\nDecoder Phase Analysis Results:")
    print(f"{'='*60}")
    print(f"Total decode time per token:    {avg_total/max_tokens:.4f} s/token")
    print(f"Total decode throughput:       {max_tokens/avg_total:.2f} tokens/s")

    if dequant_times:
        print(f"Dequantization time:           {avg_dequant:.4f} s ({avg_dequant/avg_total*100:.1f}%)")
        print(f"Other phases time:             {avg_other:.4f} s ({avg_other/avg_total*100:.1f}%)")

    # Clean up
    del llm
    torch.cuda.empty_cache()

    return {
        'total_time': avg_total,
        'dequant_time': avg_dequant,
        'other_time': avg_other,
        'throughput': max_tokens / avg_total
    }


def analyze_dequantization_overhead(model_path):
    """
    Analyze the overhead of dequantization operations.
    """
    print("\n" + "="*60)
    print("DEQUANTIZATION OVERHEAD ANALYSIS")
    print("="*60)

    configurations = [
        (False, "No quantization"),
        ("int8", "INT8 quantization"),
        ("fp8_e4m3", "FP8_e4m3 quantization"),
        ("fp8_e5m2", "FP8_e5m2 quantization"),
    ]

    results = []

    for kv_quant, name in configurations:
        result = run_detailed_decode_analysis(
            model_path, kv_quant,
            prompt_length=64,
            max_tokens=64,
            num_runs=10
        )
        results.append((name, result))

    # Generate comparison table
    print("\n" + "="*80)
    print(f"{'Configuration':<30} {'Total Time (s)':<15} {'Dequant (%)':<12} {'Throughput (t/s)':<15}")
    print(f"{'-'*80}")

    for name, result in results:
        dequant_pct = (result['dequant_time'] / result['total_time'] * 100) if result['total_time'] > 0 else 0
        print(f"{name:<30} {result['total_time']:<15.3f} {dequant_pct:<12.1f} {result['throughput']:<15.2f}")

    return results


def run_memory_bandwidth_test():
    """
    Test the memory bandwidth utilization.
    """
    print("\n" + "="*60)
    print("MEMORY BANDWIDTH TEST")
    print("="*60)

    # Create test tensors
    device = torch.device('cuda')
    head_dim = 128
    num_heads = 8
    block_size = 256
    num_blocks = 1000

    # Test INT8 dequantization bandwidth
    print("\nTesting INT8 dequantization:")
    int8_cache = torch.randint(-128, 127, (num_blocks, block_size, num_heads * head_dim),
                             dtype=torch.int8, device=device)
    scale = torch.rand((num_blocks, block_size, num_heads), dtype=torch.float32, device=device)

    from nanovllm.layers.kv_quant import dequant_kvcache

    # Run multiple times for averaging
    num_runs = 50
    times = []

    for _ in range(num_runs):
        start = time.time()
        dequant_kvcache(int8_cache, scale, num_heads, head_dim)
        torch.cuda.synchronize()
        times.append(time.time() - start)

    avg_time = sum(times)/num_runs
    total_bytes = int8_cache.nelement() + scale.nelement() * 4  # INT8 + FP32 scale
    bandwidth = (total_bytes / avg_time) / (1024**3)  # GB/s

    print(f"Average dequantization time: {avg_time:.4f} s")
    print(f"Memory bandwidth used:      {bandwidth:.2f} GB/s")

    del int8_cache, scale

    # Test FP8 dequantization bandwidth
    print("\nTesting FP8_e4m3 dequantization:")
    fp8_cache = torch.empty((num_blocks, block_size, num_heads * head_dim),
                           dtype=torch.float8_e4m3fn, device=device)
    fp8_cache.uniform_(-127, 127)
    scale = torch.rand((num_blocks, block_size, num_heads), dtype=torch.float32, device=device)

    from nanovllm.layers.kv_quant import dequant_kvcache_fp8

    times = []
    for _ in range(num_runs):
        start = time.time()
        dequant_kvcache_fp8(fp8_cache, scale, num_heads, head_dim, format='fp8_e4m3')
        torch.cuda.synchronize()
        times.append(time.time() - start)

    avg_time = sum(times)/num_runs
    total_bytes = fp8_cache.nelement() + scale.nelement() * 4  # FP8 + FP32 scale
    bandwidth = (total_bytes / avg_time) / (1024**3)  # GB/s

    print(f"Average dequantization time: {avg_time:.4f} s")
    print(f"Memory bandwidth used:      {bandwidth:.2f} GB/s")

    return {
        'int8_bandwidth': bandwidth,
        'fp8_bandwidth': bandwidth
    }


def main():
    print("="*60)
    print("Decoder Phase Performance Analysis Test")
    print("="*60)

    model_path = "/home/u22/ai_projects/Qwen3-0.6B"

    # Run detailed decode analysis
    detailed_results = analyze_dequantization_overhead(model_path)

    # Run memory bandwidth test
    bandwidth_results = run_memory_bandwidth_test()

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    print("\nKey Findings:")
    print("-" * 60)

    # Analyze dequantization overhead
    for config, result in zip([
        "No quantization",
        "INT8 quantization",
        "FP8_e4m3 quantization",
        "FP8_e5m2 quantization"
    ], detailed_results):
        name, res = result
        print(f"\n{name}:")
        print(f"  Total decoder time:    {res['total_time']:.3f} s")
        if res['dequant_time'] > 0:
            print(f"  Dequantization time:   {res['dequant_time']:.3f} s ({res['dequant_time']/res['total_time']*100:.1f}%)")
        print(f"  Throughput:            {res['throughput']:.2f} tokens/s")

    print(f"\nMemory bandwidth usage (approx):")
    print(f"  Dequantization operations: ~{bandwidth_results['int8_bandwidth']:.1f} GB/s")
    print()

    print("="*60)
    print("END OF ANALYSIS")
    print("="*60)


if __name__ == "__main__":
    main()
