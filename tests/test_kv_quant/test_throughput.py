#!/usr/bin/env python3
"""
KV Cache 量化吞吐量对比

测量不同量化格式对推理吞吐量的影响。
每个配置在独立子进程中运行，避免 NCCL 清理问题。
"""

import json
import subprocess
import sys


# 子进程中执行的测量脚本
MEASURE_SCRIPT = '''
import json
import torch
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams

model_path = {model_path!r}
kv_quant = {kv_quant!r}
batch_size = {batch_size}
max_input_len = {max_input_len}
max_output_len = {max_output_len}
num_runs = {num_runs}

seed(0)

llm = LLM(model_path, enforce_eager=True, tensor_parallel_size=1, kv_quant=kv_quant)
sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(20, max_output_len))
                  for _ in range(batch_size)]
prompt_token_ids = [[randint(0, 10000) for _ in range(randint(20, max_input_len))]
                   for _ in range(batch_size)]

# Warmup
llm.generate(["Warming up: "], SamplingParams())

# 测试多次取平均
throughputs = []
total_tokens_list = []
durations = []

for _ in range(num_runs):
    t = time.time()
    outputs = llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    duration = time.time() - t

    total_tokens = sum(len(output["token_ids"]) for output in outputs)
    throughput = total_tokens / duration

    throughputs.append(throughput)
    total_tokens_list.append(total_tokens)
    durations.append(duration)

avg_throughput = sum(throughputs) / num_runs
avg_duration = sum(durations) / num_runs
avg_total_tokens = sum(total_tokens_list) / num_runs

result = {{
    "avg_throughput": avg_throughput,
    "avg_duration": avg_duration,
    "avg_total_tokens": avg_total_tokens,
    "throughputs": throughputs,
}}
print("__RESULT__" + json.dumps(result))
'''


def run_in_subprocess(model_path, kv_quant, batch_size, max_input_len, max_output_len, num_runs=3):
    """在独立子进程中运行单个配置的测量"""
    script = MEASURE_SCRIPT.format(
        model_path=model_path,
        kv_quant=kv_quant,
        batch_size=batch_size,
        max_input_len=max_input_len,
        max_output_len=max_output_len,
        num_runs=num_runs,
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=300,
    )
    # 从输出中提取结果
    for line in result.stdout.split("\n"):
        if line.startswith("__RESULT__"):
            return json.loads(line[len("__RESULT__"):])
    # 如果没找到结果，返回错误
    return {"error": result.stderr[-500:] if result.stderr else "unknown error"}


def main():
    print("=" * 60)
    print("KV Cache 量化吞吐量对比")
    print("=" * 60)

    model_path = "/home/u22/ai_projects/Qwen3-0.6B"
    batch_size = 8
    max_input_len = 64
    max_output_len = 64

    configurations = [
        (False, "No quantization"),
        ("int8", "INT8"),
        ("fp8_e4m3", "FP8_e4m3"),
        ("fp8_e5m2", "FP8_e5m2"),
    ]

    results = []
    baseline_throughput = None

    for kv_quant, name in configurations:
        print(f"\n测试 {name} 吞吐量...")
        perf = run_in_subprocess(model_path, kv_quant, batch_size, max_input_len, max_output_len)

        if "error" in perf:
            print(f"  Error: {perf['error'][:200]}")
            continue

        if baseline_throughput is None:
            baseline_throughput = perf["avg_throughput"]

        overhead_pct = (1 - perf["avg_throughput"] / baseline_throughput) * 100 if baseline_throughput > 0 else 0

        results.append({
            "config": name,
            "kv_quant": kv_quant if kv_quant else "none",
            "avg_throughput": perf["avg_throughput"],
            "avg_duration": perf["avg_duration"],
            "avg_total_tokens": perf["avg_total_tokens"],
            "overhead_pct": overhead_pct,
        })
        print(f"  Throughput: {perf['avg_throughput']:.2f} tok/s, "
              f"Duration: {perf['avg_duration']:.2f}s, "
              f"Overhead: {overhead_pct:.1f}%")

    # 输出对比表
    print("\n" + "=" * 70)
    print(f"{'Config':<20} {'Throughput (tok/s)':<20} {'Duration (s)':<15} {'Overhead':<10}")
    print("-" * 70)
    for r in results:
        print(f"{r['config']:<20} {r['avg_throughput']:<20.2f} {r['avg_duration']:<15.2f} {r['overhead_pct']:<10.1f}%")

    output = {
        "test_name": "kv_quant_throughput",
        "batch_size": batch_size,
        "max_input_len": max_input_len,
        "max_output_len": max_output_len,
        "results": results,
    }
    with open("tests/test_kv_quant/throughput_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\n结果已保存到 tests/test_kv_quant/throughput_results.json")
    return output


if __name__ == "__main__":
    main()
