#!/usr/bin/env python3
"""
显存压力下的抢占行为测试

验证在 KV Cache 显存不足时抢占机制正常工作：
- 设置低 gpu_memory_utilization 人为限制显存
- 发送大量长序列请求，触发抢占
- 记录抢占次数、被抢占的序列、最终所有请求是否都完成
"""

import gc
import time
import json
import torch
from random import randint, seed
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler


def test_with_memory_pressure(model_path, gpu_memory_utilization, num_seqs, max_input_len, max_output_len):
    """在指定显存限制下运行测试，跟踪抢占行为"""
    seed(0)

    # 记录抢占事件
    preemption_events = []
    original_preempt = Scheduler.preempt

    def patched_preempt(self, seq):
        preemption_events.append({
            "step": len(preemption_events),
            "seq_id": seq.seq_id,
            "num_tokens": seq.num_tokens,
            "num_completion_tokens": seq.num_completion_tokens,
            "remaining_tokens": seq.max_tokens - seq.num_completion_tokens,
        })
        original_preempt(self, seq)

    Scheduler.preempt = patched_preempt

    try:
        llm = LLM(
            model_path,
            enforce_eager=True,
            max_model_len=1024,
            gpu_memory_utilization=gpu_memory_utilization,
        )

        prompt_token_ids = [[randint(0, 10000) for _ in range(randint(50, max_input_len))]
                           for _ in range(num_seqs)]
        sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(50, max_output_len))
                          for _ in range(num_seqs)]

        llm.generate(["Warming up: "], SamplingParams())

        t = time.time()
        outputs = llm.generate(prompt_token_ids, sampling_params, use_tqdm=False, batch_size=8)
        duration = time.time() - t

        total_tokens = sum(len(output["token_ids"]) for output in outputs)
        completed_seqs = len(outputs)

        result = {
            "gpu_memory_utilization": gpu_memory_utilization,
            "num_seqs": num_seqs,
            "completed_seqs": completed_seqs,
            "completion_rate": completed_seqs / num_seqs * 100,
            "total_tokens": total_tokens,
            "duration": duration,
            "throughput": total_tokens / duration,
            "num_preemptions": len(preemption_events),
            "preemption_events": preemption_events[:50],  # 只保存前 50 个
        }

        llm.exit()
        del llm
        gc.collect()
        torch.cuda.empty_cache()

        return result

    except Exception as e:
        print(f"  Error: {e}")
        try:
            llm.exit()
        except Exception:
            pass
        try:
            del llm
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "gpu_memory_utilization": gpu_memory_utilization,
            "error": str(e),
            "num_preemptions": len(preemption_events),
        }
    finally:
        Scheduler.preempt = original_preempt


def main():
    print("=" * 60)
    print("显存压力下的抢占行为测试")
    print("=" * 60)

    model_path = "/home/u22/ai_projects/Qwen3-0.6B"
    num_seqs = 16
    max_input_len = 128
    max_output_len = 64

    # 测试不同的显存限制
    memory_levels = [0.9, 0.7, 0.5]
    results = []

    for mem_level in memory_levels:
        print(f"\n测试 gpu_memory_utilization={mem_level}...")
        result = test_with_memory_pressure(model_path, mem_level, num_seqs, max_input_len, max_output_len)
        results.append(result)

        if "error" in result:
            print(f"  错误: {result['error']}")
        else:
            print(f"  完成: {result['completed_seqs']}/{num_seqs} ({result['completion_rate']:.0f}%)")
            print(f"  抢占次数: {result['num_preemptions']}")
            print(f"  吞吐量: {result['throughput']:.2f} tok/s")

    # 输出对比表
    print("\n" + "=" * 70)
    print(f"{'Mem Limit':<12} {'Completed':<12} {'Preemptions':<15} {'Throughput':<15} {'Duration':<10}")
    print("-" * 70)
    for r in results:
        if "error" in r:
            print(f"{r['gpu_memory_utilization']:<12.1f} {'ERROR':<12} {r['num_preemptions']:<15} {'-':<15} {'-':<10}")
        else:
            print(f"{r['gpu_memory_utilization']:<12.1f} "
                  f"{r['completed_seqs']}/{num_seqs:<8} "
                  f"{r['num_preemptions']:<15} "
                  f"{r['throughput']:<15.2f} "
                  f"{r['duration']:<10.2f}")

    output = {
        "test_name": "memory_pressure",
        "num_seqs": num_seqs,
        "max_input_len": max_input_len,
        "max_output_len": max_output_len,
        "results": results,
    }
    with open("tests/test_preemptive_scheduling/memory_pressure_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("\n结果已保存到 tests/test_preemptive_scheduling/memory_pressure_results.json")
    return output


if __name__ == "__main__":
    main()
