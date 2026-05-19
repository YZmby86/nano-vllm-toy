#!/usr/bin/env python3
"""
KV Cache 量化显存节省测量

对比无量化 vs INT8 vs FP8 的实际 GPU 显存占用，
计算实际节省比例 vs 理论值。

每个配置在独立子进程中运行，避免 NCCL 清理问题。
"""

import json
import subprocess
import sys


# 子进程中执行的测量脚本
MEASURE_SCRIPT = '''
import torch
from nanovllm import LLM, SamplingParams

model_path = {model_path!r}
kv_quant = {kv_quant!r}
batch_size = {batch_size}
prompt_length = {prompt_length}
max_tokens = {max_tokens}

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

base_prompt = "Hello, world! "
prompt = base_prompt * (prompt_length // len(base_prompt) + 1)
prompt = prompt[:prompt_length]

llm = LLM(model_path, enforce_eager=True, tensor_parallel_size=1, kv_quant=kv_quant)
sampling_params = SamplingParams(temperature=0.1, max_tokens=max_tokens)

# Warmup
for _ in range(2):
    llm.generate([prompt], sampling_params, use_tqdm=False)

# 测试
prompts = [prompt] * batch_size
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

llm.generate(prompts, sampling_params, use_tqdm=False)
torch.cuda.synchronize()

memory_allocated = torch.cuda.memory_stats()["allocated_bytes.all.current"] / (1024 ** 2)
memory_peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"] / (1024 ** 2)

# 获取 KV cache 信息
cache = llm.model_runner.kv_cache
scale = llm.model_runner.kv_scale if hasattr(llm.model_runner, "kv_scale") else None
cache_mb = cache.nelement() * cache.element_size() / 1024**2
scale_mb = scale.nelement() * scale.element_size() / 1024**2 if scale is not None else 0
num_blocks = cache.shape[2]

import json
result = {{
    "allocated_mb": memory_allocated,
    "peak_mb": memory_peak,
    "num_blocks": num_blocks,
    "kv_cache_mb": cache_mb,
    "scale_mb": scale_mb,
    "model_and_overhead_mb": memory_allocated - cache_mb - scale_mb,
    "dtype": str(cache.dtype),
}}
print("__RESULT__" + json.dumps(result))
'''


def run_in_subprocess(model_path, kv_quant, batch_size, prompt_length, max_tokens):
    """在独立子进程中运行单个配置的测量"""
    script = MEASURE_SCRIPT.format(
        model_path=model_path,
        kv_quant=kv_quant,
        batch_size=batch_size,
        prompt_length=prompt_length,
        max_tokens=max_tokens,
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
    print("KV Cache 量化显存节省测量")
    print("=" * 60)

    model_path = "/home/u22/ai_projects/Qwen3-0.6B"
    batch_size = 8
    prompt_length = 64
    max_tokens = 64

    configurations = [
        (False, "No quantization"),
        ("int8", "INT8"),
        ("fp8_e4m3", "FP8_e4m3"),
        ("fp8_e5m2", "FP8_e5m2"),
    ]

    results = []
    baseline_mem = None

    for kv_quant, name in configurations:
        print(f"\n测试 {name}...")
        mem = run_in_subprocess(model_path, kv_quant, batch_size, prompt_length, max_tokens)

        if "error" in mem:
            print(f"  Error: {mem['error'][:200]}")
            continue

        if baseline_mem is None:
            baseline_mem = mem["allocated_mb"]

        savings_pct = (1 - mem["allocated_mb"] / baseline_mem) * 100 if baseline_mem > 0 else 0

        results.append({
            "config": name,
            "kv_quant": kv_quant if kv_quant else "none",
            "allocated_mb": mem["allocated_mb"],
            "peak_mb": mem["peak_mb"],
            "num_blocks": mem["num_blocks"],
            "kv_cache_mb": mem["kv_cache_mb"],
            "scale_mb": mem["scale_mb"],
            "model_and_overhead_mb": mem["model_and_overhead_mb"],
            "savings_pct": savings_pct,
            "dtype": mem["dtype"],
        })
        print(f"  Blocks: {mem['num_blocks']}, Allocated: {mem['allocated_mb']:.1f} MB, "
              f"KV: {mem['kv_cache_mb']:.1f} MB, Scale: {mem['scale_mb']:.1f} MB, "
              f"Model+OH: {mem['model_and_overhead_mb']:.1f} MB")

    # 输出对比表
    print("\n" + "=" * 90)
    print(f"{'Config':<16} {'Blocks':<8} {'Allocated':<12} {'KV Cache':<12} {'Scale':<10} {'Model+OH':<12} {'Savings':<8}")
    print("-" * 90)
    for r in results:
        print(f"{r['config']:<16} {r['num_blocks']:<8} {r['allocated_mb']:<12.1f} "
              f"{r['kv_cache_mb']:<12.1f} {r['scale_mb']:<10.1f} {r['model_and_overhead_mb']:<12.1f} "
              f"{r['savings_pct']:<8.1f}%")

    output = {
        "test_name": "kv_quant_memory_savings",
        "batch_size": batch_size,
        "prompt_length": prompt_length,
        "max_tokens": max_tokens,
        "results": results,
    }
    with open("tests/test_kv_quant/memory_savings_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\n结果已保存到 tests/test_kv_quant/memory_savings_results.json")
    return output


if __name__ == "__main__":
    main()
