#!/usr/bin/env python3
"""
Nano-vLLM 性能测试框架

支持多种测试场景，对比优化前后的性能差异
"""

import os
import sys
import time
import argparse
import multiprocessing
from random import randint, seed, Random
from nanovllm import LLM, SamplingParams


def make_prompts(num_seqs, min_input_len, max_input_len, shared_prefix_len, vocab_size=32000):
    rng = Random(42)
    shared_prefix = [rng.randint(0, vocab_size) for _ in range(shared_prefix_len)]
    prompts = []
    for _ in range(num_seqs):
        prompt_len = rng.randint(min_input_len, max_input_len)
        suffix = [rng.randint(0, vocab_size) for _ in range(prompt_len - shared_prefix_len)]
        prompts.append(shared_prefix + suffix)
    return prompts


def test_single_batch():
    """
    单批次测试：一次性添加所有请求
    """
    seed(0)
    num_seqs = 32
    max_input_len = 256
    max_output_len = 256
    shared_prefix_len = 100

    path = os.path.expanduser("/home/u22/ai_projects/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=1024)

    prompt_token_ids = make_prompts(num_seqs, shared_prefix_len, max_input_len, shared_prefix_len)
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_output_len)) for _ in range(num_seqs)]

    print(f"=== 单批次测试 ({num_seqs} 个请求) ===")
    llm.generate(["Warming up: "], SamplingParams())

    t = time.time()
    outputs = llm.generate(prompt_token_ids, sampling_params, use_tqdm=True)
    t = (time.time() - t)
    total_tokens = sum(len(output["token_ids"]) for output in outputs)
    throughput = total_tokens / t
    print(f"总 tokens: {total_tokens}tok, 时间: {t:.2f}s, 吞吐量: {throughput:.2f}tok/s")
    print()
    return throughput


def test_multi_batch():
    """
    多批次测试：模拟连续批处理场景
    """
    seed(0)
    num_seqs = 256
    batch_size = 32
    max_input_len = 256
    max_output_len = 256
    shared_prefix_len = 100

    path = os.path.expanduser("/home/u22/ai_projects/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=1024)

    prompt_token_ids = make_prompts(num_seqs, shared_prefix_len, max_input_len, shared_prefix_len)
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_output_len)) for _ in range(num_seqs)]

    print(f"=== 多批次测试 ({num_seqs} 个请求，batch_size={batch_size}) ===")
    llm.generate(["Warming up: "], SamplingParams())

    t = time.time()
    outputs = llm.generate(prompt_token_ids, sampling_params, batch_size=batch_size, use_tqdm=True)
    t = (time.time() - t)

    total_tokens = sum(len(output["token_ids"]) for output in outputs)
    throughput = total_tokens / t
    print(f"总 tokens: {total_tokens}tok, 时间: {t:.2f}s, 吞吐量: {throughput:.2f}tok/s")
    print()
    return throughput


def test_mixed_length():
    """
    混合长度测试：包含不同输入/输出长度的请求
    """
    seed(0)
    num_seqs = 64
    max_input_len = 1024
    max_output_len = 1024
    shared_prefix_len = 50

    path = os.path.expanduser("/home/u22/ai_projects/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=2048)

    rng = Random(42)
    shared_prefix = [rng.randint(0, 32000) for _ in range(shared_prefix_len)]
    prompt_token_ids = []
    sampling_params = []

    # 创建混合长度的请求
    for i in range(num_seqs):
        if i % 3 == 0:
            # 短请求
            input_len = rng.randint(shared_prefix_len, 150)
            output_len = rng.randint(50, 150)
        elif i % 3 == 1:
            # 中等请求
            input_len = rng.randint(shared_prefix_len, 400)
            output_len = rng.randint(200, 400)
        else:
            # 长请求
            input_len = rng.randint(600, max_input_len)
            output_len = rng.randint(600, max_output_len)

        suffix = [rng.randint(0, 32000) for _ in range(input_len - shared_prefix_len)]
        prompt_token_ids.append(shared_prefix + suffix)
        sampling_params.append(SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=output_len))

    print(f"=== 混合长度测试 ({num_seqs} 个请求) ===")
    llm.generate(["Warming up: "], SamplingParams())

    t = time.time()
    outputs = llm.generate(prompt_token_ids, sampling_params, use_tqdm=True)
    t = (time.time() - t)
    total_tokens = sum(len(output["token_ids"]) for output in outputs)
    throughput = total_tokens / t
    print(f"总 tokens: {total_tokens}tok, 时间: {t:.2f}s, 吞吐量: {throughput:.2f}tok/s")
    print()
    return throughput


def test_stress():
    """
    压力测试：高并发请求场景
    """
    seed(0)
    num_seqs = 512
    batch_size = 64
    max_input_len = 512
    max_output_len = 512
    shared_prefix_len = 50

    path = os.path.expanduser("/home/u22/ai_projects/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=1024)

    prompt_token_ids = make_prompts(num_seqs, shared_prefix_len, max_input_len, shared_prefix_len)
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(50, max_output_len)) for _ in range(num_seqs)]

    print(f"=== 压力测试 ({num_seqs} 个请求，batch_size={batch_size}) ===")
    llm.generate(["Warming up: "], SamplingParams())

    t = time.time()
    outputs = llm.generate(prompt_token_ids, sampling_params, batch_size=batch_size, use_tqdm=True)
    t = (time.time() - t)

    total_tokens = sum(len(output["token_ids"]) for output in outputs)
    throughput = total_tokens / t
    print(f"总 tokens: {total_tokens}tok, 时间: {t:.2f}s, 吞吐量: {throughput:.2f}tok/s")
    print()
    return throughput


def run_comparison():
    """
    对比所有测试场景
    """
    print("=" * 60)
    print("Nano-vLLM 性能对比测试")
    print("=" * 60)
    print()

    results = {
        "单批次": test_single_batch(),
        "多批次": test_multi_batch(),
        "混合长度": test_mixed_length(),
        "压力测试": test_stress(),
    }

    print("=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    for scenario, throughput in results.items():
        print(f"{scenario:10s} : {throughput:.2f}tok/s")

    avg_throughput = sum(results.values()) / len(results)
    print(f"{'平均':10s} : {avg_throughput:.2f}tok/s")


def run_all_scenarios():
    """
    顺序运行所有测试场景（原 run_benchmarks.py 的功能）
    """
    print("=== 性能测试开始 ===\n")

    # 单批次测试
    try:
        print("1. 单批次测试 (32个请求)")
        throughput = test_single_batch()
        print(f"   吞吐量: {throughput:.2f} tok/s")
    except Exception as e:
        print(f"   失败: {e}")

    print()

    # 多批次测试
    try:
        print("2. 多批次测试 (256个请求，每批32个)")
        throughput = test_multi_batch()
        print(f"   吞吐量: {throughput:.2f} tok/s")
    except Exception as e:
        print(f"   失败: {e}")

    print()

    # 混合长度测试
    try:
        print("3. 混合长度测试 (64个请求)")
        throughput = test_mixed_length()
        print(f"   吞吐量: {throughput:.2f} tok/s")
    except Exception as e:
        print(f"   失败: {e}")

    print()

    # 压力测试
    try:
        print("4. 压力测试 (512个请求，每批64个)")
        throughput = test_stress()
        print(f"   吞吐量: {throughput:.2f} tok/s")
    except Exception as e:
        print(f"   失败: {e}")

    print()
    print("=== 性能测试完成 ===")


def main():
    parser = argparse.ArgumentParser(description="Nano-vLLM 性能测试框架")
    parser.add_argument("--scenario", choices=["single-batch", "multi-batch", "mixed-length", "stress", "all", "all-sequential"],
                        default="all", help="测试场景选择: all=对比模式, all-sequential=顺序运行所有测试")

    args = parser.parse_args()

    if args.scenario == "single-batch":
        test_single_batch()
    elif args.scenario == "multi-batch":
        test_multi_batch()
    elif args.scenario == "mixed-length":
        test_mixed_length()
    elif args.scenario == "stress":
        test_stress()
    elif args.scenario == "all-sequential":
        if sys.platform != 'win32':
            multiprocessing.set_start_method('spawn')
        run_all_scenarios()
    else:
        run_comparison()


if __name__ == "__main__":
    main()
