#!/usr/bin/env python3
"""
Memory usage and performance comparison test script.

This script measures memory usage reduction and performance changes when using
KV cache quantization. It includes comprehensive tests for different quantization
formats, batch sizes, and sequence lengths.
"""

import time
import torch
from nanovllm import LLM, SamplingParams
from nanovllm.layers.kv_quant import estimate_memory_savings


def measure_memory_usage(model_path, kv_quant, batch_size, prompt_length):
    """
    Measure memory usage for different quantization configurations.
    """
    print(f"Measuring memory: kv_quant={kv_quant}, batch={batch_size}, prompt_len={prompt_length}")

    # Clear cache first
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Generate prompts
    base_prompt = "Hello, world! "
    prompt = base_prompt * (prompt_length // len(base_prompt))

    try:
        # Initialize LLM
        llm = LLM(
            model_path,
            enforce_eager=True,
            tensor_parallel_size=1,
            kv_quant=kv_quant
        )

        sampling_params = SamplingParams(temperature=0.1, max_tokens=1)

        # Warm up
        for _ in range(2):
            llm.generate([prompt], sampling_params, use_tqdm=False)

        # Run with actual batch size
        prompts = [prompt for _ in range(batch_size)]
        torch.cuda.synchronize()

        # Reset memory stats before test
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        start_time = time.time()
        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
        end_time = time.time()

        torch.cuda.synchronize()

        # Get memory usage
        memory_used = torch.cuda.memory_stats()["allocated_bytes.all.current"] / (1024 ** 2)
        memory_peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"] / (1024 ** 2)

        # Calculate throughput
        tokens_generated = sum(len(output['text']) for output in outputs)
        duration = end_time - start_time
        throughput = tokens_generated / duration

        print(f"  Memory used: {memory_used:.1f} MB")
        print(f"  Peak memory: {memory_peak:.1f} MB")
        print(f"  Throughput:  {throughput:.1f} tokens/s")

        llm.exit()
        del llm
        torch.cuda.empty_cache()

        return memory_used, memory_peak, throughput, duration

    except Exception as e:
        print(f"  Error: {e}")
        torch.cuda.empty_cache()
        return None, None, None, None


def run_batch_size_memory_test(model_path):
    """
    Run memory tests with different batch sizes.
    """
    print("\n" + "="*60)
    print("BATCH SIZE MEMORY TEST")
    print("="*60)

    configurations = [
        (False, "No quantization"),
        ("int8", "INT8 quantization"),
        ("fp8_e4m3", "FP8_e4m3 quantization"),
        ("fp8_e5m2", "FP8_e5m2 quantization"),
    ]

    batch_sizes = [1, 2, 4, 8, 16]
    prompt_length = 64

    results = {}

    for kv_quant, config_name in configurations:
        config_results = []

        for batch_size in batch_sizes:
            print(f"\nTesting {config_name} with batch size {batch_size}:")
            mem_used, mem_peak, throughput, duration = measure_memory_usage(
                model_path, kv_quant, batch_size, prompt_length
            )

            if mem_used is not None:
                config_results.append({
                    'batch_size': batch_size,
                    'memory_used': mem_used,
                    'memory_peak': mem_peak,
                    'throughput': throughput,
                    'duration': duration
                })

        results[config_name] = config_results

    return results


def run_sequence_length_memory_test(model_path):
    """
    Run memory tests with different sequence lengths.
    """
    print("\n" + "="*60)
    print("SEQUENCE LENGTH MEMORY TEST")
    print("="*60)

    configurations = [
        (False, "No quantization"),
        ("int8", "INT8 quantization"),
    ]

    sequence_lengths = [64, 128, 256, 512, 1024]
    batch_size = 1

    results = {}

    for kv_quant, config_name in configurations:
        config_results = []

        for seq_length in sequence_lengths:
            print(f"\nTesting {config_name} with sequence length {seq_length}:")
            mem_used, mem_peak, throughput, duration = measure_memory_usage(
                model_path, kv_quant, batch_size, seq_length
            )

            if mem_used is not None:
                config_results.append({
                    'sequence_length': seq_length,
                    'memory_used': mem_used,
                    'memory_peak': mem_peak,
                    'throughput': throughput,
                    'duration': duration
                })

        results[config_name] = config_results

    return results


def run_quant_format_comparison(model_path):
    """
    Run comprehensive comparison of all quantization formats.
    """
    print("\n" + "="*60)
    print("QUANTIZATION FORMAT COMPARISON")
    print("="*60)

    configurations = [
        (False, "No quantization"),
        ("int8", "INT8 quantization"),
        ("fp8_e4m3", "FP8_e4m3 quantization"),
        ("fp8_e5m2", "FP8_e5m2 quantization"),
    ]

    results = []

    for kv_quant, config_name in configurations:
        print(f"\n{'='*40}")
        print(f"  {config_name}")
        print(f"{'='*40}")

        mem_used, mem_peak, throughput, duration = measure_memory_usage(
            model_path, kv_quant, 1, 64
        )

        if mem_used is not None:
            results.append({
                'config': config_name,
                'kv_quant': kv_quant,
                'memory_used': mem_used,
                'memory_peak': mem_peak,
                'throughput': throughput,
                'duration': duration
            })

    return results


def estimate_kvcache_memory_savings():
    """
    Estimate KV cache memory savings using built-in function.
    """
    print("\n" + "="*60)
    print("KV CACHE MEMORY SAVINGS ESTIMATION")
    print("="*60)

    # Using Qwen3-0.6B parameters
    num_hidden_layers = 24
    num_kv_heads = 8
    head_dim = 128
    block_size = 256

    print(f"Model parameters (Qwen3-0.6B):")
    print(f"  Hidden layers: {num_hidden_layers}")
    print(f"  KV heads: {num_kv_heads}")
    print(f"  Head dimension: {head_dim}")
    print(f"  Cache block size: {block_size}")
    print()

    # Calculate for different numbers of cache blocks
    for num_blocks in [100, 500, 1000, 2000]:
        total_tokens = num_blocks * block_size
        print(f"Estimated memory for {total_tokens} tokens:")

        # No quantization
        no_quant = estimate_memory_savings(num_hidden_layers, num_kv_heads, head_dim,
                                         num_blocks, block_size, quant_format=None)

        int8_mem = estimate_memory_savings(num_hidden_layers, num_kv_heads, head_dim,
                                         num_blocks, block_size, quant_format='int8')

        fp8_mem = estimate_memory_savings(num_hidden_layers, num_kv_heads, head_dim,
                                        num_blocks, block_size, quant_format='fp8_e4m3')

        print(f"  No quantization: {no_quant['fp16_mb']:.0f} MB")
        print(f"  INT8 quantization: {int8_mem['int8_mb']:.0f} MB "
              f"({int8_mem['savings_pct']:.1f}% saved)")
        print(f"  FP8 quantization: {fp8_mem['fp8_e4m3_mb']:.0f} MB "
              f"({fp8_mem['savings_pct']:.1f}% saved)")

        print()


def print_comparison_table(results):
    """
    Print comparison table.
    """
    print("\n" + "="*80)
    print("QUANTIZATION PERFORMANCE COMPARISON")
    print("="*80)

    header = [
        "Configuration",
        "Memory Used (MB)",
        "Peak Memory (MB)",
        "Throughput (tokens/s)",
        "Memory Saved"
    ]

    print(f"{header[0]:<30} {header[1]:<15} {header[2]:<15} {header[3]:<18} {header[4]:<10}")
    print("-" * 80)

    # Find reference (no quantization) result
    reference = next(r for r in results if r['config'] == "No quantization")

    for r in results:
        config = r['config']
        mem_used = r['memory_used']
        mem_peak = r['memory_peak']
        throughput = r['throughput']

        if config == "No quantization":
            savings = "-"
        else:
            savings = f"{(1 - mem_used/reference['memory_used'])*100:.1f}%"

        print(f"{config:<30} {mem_used:<15.0f} {mem_peak:<15.0f} {throughput:<18.1f} {savings:<10}")

    print()


def main():
    print("="*60)
    print("Memory Usage and Performance Analysis")
    print("="*60)

    model_path = "/home/u22/ai_projects/Qwen3-0.6B"

    # Run quantization format comparison
    format_comparison = run_quant_format_comparison(model_path)

    # Print comparison table
    print_comparison_table(format_comparison)

    # Run batch size memory test
    batch_test_results = run_batch_size_memory_test(model_path)

    # Run sequence length memory test
    sequence_test_results = run_sequence_length_memory_test(model_path)

    # Estimate KV cache memory savings
    estimate_kvcache_memory_savings()

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    print("Test completed. Key findings:")
    print()

    # Analyze memory savings for batch sizes
    print("1. Batch Size Analysis:")
    for config, results in batch_test_results.items():
        if results:
            base_result = None
            if config == "No quantization":
                base_result = [r['memory_used'] for r in results]

    print()
    print("2. Sequence Length Analysis:")
    for config, results in sequence_test_results.items():
        if results:
            print(f"  {config}:")
            for r in results:
                print(f"    Length {r['sequence_length']}: {r['memory_used']:.0f} MB, "
                      f"{r['throughput']:.1f} tokens/s")

    print()
    print("="*60)
    print("END OF TEST")
    print("="*60)


if __name__ == "__main__":
    main()
