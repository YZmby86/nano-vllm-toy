#!/usr/bin/env python3
"""
Continuous Batching 吞吐量对比

对比连续批处理（小 batch_size，增量提交）vs 静态批处理（大 batch_size，一次性提交）
的吞吐量差异。
"""

import time
import json
import torch
from random import randint, seed
from nanovllm import LLM, SamplingParams


def run_static_batching(model_path, num_seqs=16, max_input_len=128, max_output_len=128):
    """静态批处理：一次性提交所有请求"""
    seed(0)

    llm = LLM(model_path, enforce_eager=True, max_model_len=512)
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_output_len))
                      for _ in range(num_seqs)]

    llm.generate(["Warming up: "], SamplingParams())

    t = time.time()
    outputs = llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    duration = time.time() - t

    total_tokens = sum(len(output["token_ids"]) for output in outputs)
    throughput = total_tokens / duration

    llm.exit()
    del llm
    torch.cuda.empty_cache()

    return {
        "total_tokens": total_tokens,
        "duration": duration,
        "throughput": throughput,
    }


def run_continuous_batching(model_path, num_seqs=16, batch_size=4, max_input_len=128, max_output_len=128):
    """连续批处理：分批提交，每批 batch_size 个"""
    seed(0)

    llm = LLM(model_path, enforce_eager=True, max_model_len=512)
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_output_len))
                      for _ in range(num_seqs)]

    llm.generate(["Warming up: "], SamplingParams())

    t = time.time()
    all_outputs = []
    for i in range(0, num_seqs, batch_size):
        end = min(i + batch_size, num_seqs)
        batch_prompts = prompt_token_ids[i:end]
        batch_params = sampling_params[i:end]
        outputs = llm.generate(batch_prompts, batch_params, use_tqdm=False, batch_size=batch_size)
        all_outputs.extend(outputs)
    duration = time.time() - t

    total_tokens = sum(len(output["token_ids"]) for output in all_outputs)
    throughput = total_tokens / duration

    llm.exit()
    del llm
    torch.cuda.empty_cache()

    return {
        "total_tokens": total_tokens,
        "duration": duration,
        "throughput": throughput,
    }


def main():
    print("=" * 60)
    print("Continuous Batching 吞吐量对比")
    print("=" * 60)

    model_path = "/home/u22/ai_projects/Qwen3-0.6B"
    num_seqs = 16

    # 静态批处理
    print("\n测试静态批处理 (一次性提交全部请求)...")
    static_result = run_static_batching(model_path, num_seqs)
    print(f"  总 tokens: {static_result['total_tokens']}")
    print(f"  耗时: {static_result['duration']:.2f}s")
    print(f"  吞吐量: {static_result['throughput']:.2f} tok/s")

    # 连续批处理 (不同 batch_size)
    batch_sizes = [4, 8]
    cb_results = []

    for bs in batch_sizes:
        print(f"\n测试连续批处理 (batch_size={bs})...")
        cb_result = run_continuous_batching(model_path, num_seqs, bs)
        improvement = (cb_result["throughput"] / static_result["throughput"] - 1) * 100
        cb_results.append({
            "batch_size": bs,
            **cb_result,
            "improvement_pct": improvement,
        })
        print(f"  总 tokens: {cb_result['total_tokens']}")
        print(f"  耗时: {cb_result['duration']:.2f}s")
        print(f"  吞吐量: {cb_result['throughput']:.2f} tok/s")
        print(f"  相对静态批处理: {improvement:+.1f}%")

    # 输出对比表
    print("\n" + "=" * 70)
    print(f"{'Mode':<25} {'Throughput (tok/s)':<20} {'Duration (s)':<15} {'Improvement':<10}")
    print("-" * 70)
    print(f"{'Static (all at once)':<25} {static_result['throughput']:<20.2f} {static_result['duration']:<15.2f} {'baseline':<10}")
    for r in cb_results:
        print(f"{'Continuous (bs=' + str(r['batch_size']) + ')':<25} {r['throughput']:<20.2f} {r['duration']:<15.2f} {r['improvement_pct']:+.1f}%")

    output = {
        "test_name": "batching_throughput",
        "num_seqs": num_seqs,
        "static_batching": static_result,
        "continuous_batching": cb_results,
    }
    with open("tests/test_continuous_batching/throughput_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\n结果已保存到 tests/test_continuous_batching/throughput_results.json")
    return output


if __name__ == "__main__":
    main()
