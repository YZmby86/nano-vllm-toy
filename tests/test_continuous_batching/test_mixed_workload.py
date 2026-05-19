#!/usr/bin/env python3
"""
混合负载测试

在不同请求特征下验证连续批处理的公平性和效率：
- 纯短请求
- 纯长请求
- 混合（短/中/长各 1/3）
"""

import time
import json
import torch
from random import randint, seed
from nanovllm import LLM, SamplingParams


def run_workload(model_path, workload_name, num_seqs, input_range, output_range, batch_size=8):
    """运行指定负载"""
    seed(0)

    llm = LLM(model_path, enforce_eager=True, max_model_len=1024)

    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(*input_range))]
                       for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(*output_range))
                      for _ in range(num_seqs)]

    llm.generate(["Warming up: "], SamplingParams())

    t = time.time()
    outputs = llm.generate(prompt_token_ids, sampling_params, use_tqdm=False, batch_size=batch_size)
    duration = time.time() - t

    total_tokens = sum(len(output["token_ids"]) for output in outputs)

    # 计算每请求的延迟
    per_request_tokens = [len(output["token_ids"]) for output in outputs]

    result = {
        "workload": workload_name,
        "num_seqs": num_seqs,
        "total_tokens": total_tokens,
        "duration": duration,
        "throughput": total_tokens / duration,
        "avg_tokens_per_request": total_tokens / num_seqs,
        "min_tokens": min(per_request_tokens),
        "max_tokens": max(per_request_tokens),
    }

    llm.exit()
    del llm
    torch.cuda.empty_cache()

    return result


def run_mixed_workload(model_path, num_seqs=18, batch_size=8):
    """运行混合负载"""
    seed(0)

    llm = LLM(model_path, enforce_eager=True, max_model_len=1024)

    prompt_token_ids = []
    sampling_params = []

    for i in range(num_seqs):
        if i % 3 == 0:
            # 短请求
            input_len = randint(30, 80)
            output_len = randint(20, 60)
        elif i % 3 == 1:
            # 中请求
            input_len = randint(150, 300)
            output_len = randint(100, 200)
        else:
            # 长请求
            input_len = randint(400, 600)
            output_len = randint(200, 400)

        prompt_token_ids.append([randint(0, 10000) for _ in range(input_len)])
        sampling_params.append(SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=output_len))

    llm.generate(["Warming up: "], SamplingParams())

    t = time.time()
    outputs = llm.generate(prompt_token_ids, sampling_params, use_tqdm=False, batch_size=batch_size)
    duration = time.time() - t

    total_tokens = sum(len(output["token_ids"]) for output in outputs)
    per_request_tokens = [len(output["token_ids"]) for output in outputs]

    # 按短/中/长分组统计
    short_tokens = [per_request_tokens[i] for i in range(0, num_seqs, 3)]
    medium_tokens = [per_request_tokens[i] for i in range(1, num_seqs, 3)]
    long_tokens = [per_request_tokens[i] for i in range(2, num_seqs, 3)]

    result = {
        "workload": "mixed",
        "num_seqs": num_seqs,
        "total_tokens": total_tokens,
        "duration": duration,
        "throughput": total_tokens / duration,
        "short_avg_tokens": sum(short_tokens) / len(short_tokens) if short_tokens else 0,
        "medium_avg_tokens": sum(medium_tokens) / len(medium_tokens) if medium_tokens else 0,
        "long_avg_tokens": sum(long_tokens) / len(long_tokens) if long_tokens else 0,
    }

    llm.exit()
    del llm
    torch.cuda.empty_cache()

    return result


def main():
    print("=" * 60)
    print("混合负载测试")
    print("=" * 60)

    model_path = "/home/u22/ai_projects/Qwen3-0.6B"
    num_seqs = 18

    workloads = [
        ("short", (30, 80), (20, 60)),
        ("medium", (100, 200), (60, 120)),
        ("long", (200, 400), (100, 200)),
    ]

    results = []

    for name, input_range, output_range in workloads:
        print(f"\n测试 {name} 负载 (input={input_range}, output={output_range})...")
        result = run_workload(model_path, name, num_seqs, input_range, output_range)
        results.append(result)
        print(f"  Throughput: {result['throughput']:.2f} tok/s, "
              f"Avg tokens/req: {result['avg_tokens_per_request']:.0f}")

    # 混合负载
    print("\n测试混合负载 (短/中/长各 1/3)...")
    mixed_result = run_mixed_workload(model_path, num_seqs)
    results.append(mixed_result)
    print(f"  Throughput: {mixed_result['throughput']:.2f} tok/s")
    print(f"  Short avg: {mixed_result['short_avg_tokens']:.0f} tok, "
          f"Medium avg: {mixed_result['medium_avg_tokens']:.0f} tok, "
          f"Long avg: {mixed_result['long_avg_tokens']:.0f} tok")

    # 输出对比表
    print("\n" + "=" * 70)
    print(f"{'Workload':<15} {'Throughput (tok/s)':<20} {'Duration (s)':<15} {'Seqs':<8}")
    print("-" * 70)
    for r in results:
        print(f"{r['workload']:<15} {r['throughput']:<20.2f} {r['duration']:<15.2f} {r['num_seqs']:<8}")

    output = {
        "test_name": "mixed_workload",
        "num_seqs": num_seqs,
        "results": results,
    }
    with open("tests/test_continuous_batching/mixed_workload_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\n结果已保存到 tests/test_continuous_batching/mixed_workload_results.json")
    return output


if __name__ == "__main__":
    main()
