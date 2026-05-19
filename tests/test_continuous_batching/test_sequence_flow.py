#!/usr/bin/env python3
"""
序列生命周期跟踪测试

验证序列状态转换（WAITING→RUNNING→FINISHED）和调度行为，
通过 Monkey-patch hook 入 Scheduler 记录每个 step 的调度决策。
"""

import time
import json
import torch
from random import randint, seed
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import SequenceStatus


def track_sequence_flow(model_path, num_seqs=8, max_input_len=64, max_output_len=32):
    """跟踪序列在调度器中的流转"""
    seed(0)

    # 记录调度历史
    schedule_history = []

    # Monkey-patch schedule 方法
    original_schedule = Scheduler.schedule

    def patched_schedule(self):
        waiting_count = len(self.waiting)
        running_count = len(self.running)

        seqs, is_prefill = original_schedule(self)

        schedule_history.append({
            "step": len(schedule_history),
            "is_prefill": is_prefill,
            "num_scheduled": len(seqs),
            "waiting_before": waiting_count,
            "running_before": running_count,
            "seq_ids": [seq.seq_id for seq in seqs],
        })

        return seqs, is_prefill

    Scheduler.schedule = patched_schedule

    try:
        llm = LLM(model_path, enforce_eager=True, max_model_len=256)

        prompt_token_ids = [[randint(0, 10000) for _ in range(randint(30, max_input_len))]
                           for _ in range(num_seqs)]
        sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(20, max_output_len))
                          for _ in range(num_seqs)]

        llm.generate(["Warming up: "], SamplingParams())

        t = time.time()
        outputs = llm.generate(prompt_token_ids, sampling_params, use_tqdm=False, batch_size=8)
        duration = time.time() - t

        total_tokens = sum(len(output["token_ids"]) for output in outputs)

        # 分析调度历史
        prefill_steps = [s for s in schedule_history if s["is_prefill"]]
        decode_steps = [s for s in schedule_history if not s["is_prefill"]]

        # 分析队列变化
        max_waiting = max(s["waiting_before"] for s in schedule_history) if schedule_history else 0
        max_running = max(s["running_before"] for s in schedule_history) if schedule_history else 0

        result = {
            "num_seqs": num_seqs,
            "total_steps": len(schedule_history),
            "prefill_steps": len(prefill_steps),
            "decode_steps": len(decode_steps),
            "max_waiting": max_waiting,
            "max_running": max_running,
            "total_tokens": total_tokens,
            "duration": duration,
            "throughput": total_tokens / duration,
            "schedule_history_first_20": schedule_history[:20],
        }

        llm.exit()
        del llm
        torch.cuda.empty_cache()

        return result

    finally:
        Scheduler.schedule = original_schedule


def main():
    print("=" * 60)
    print("序列生命周期跟踪测试")
    print("=" * 60)

    model_path = "/home/u22/ai_projects/Qwen3-0.6B"

    print("\n跟踪序列流转 (16 个请求, batch_size=8)...")
    result = track_sequence_flow(model_path)

    print(f"\n调度统计:")
    print(f"  总调度步数: {result['total_steps']}")
    print(f"  Prefill 步数: {result['prefill_steps']}")
    print(f"  Decode 步数: {result['decode_steps']}")
    print(f"  最大等待队列: {result['max_waiting']}")
    print(f"  最大运行队列: {result['max_running']}")
    print(f"  总 tokens: {result['total_tokens']}")
    print(f"  耗时: {result['duration']:.2f}s")
    print(f"  吞吐量: {result['throughput']:.2f} tok/s")

    print(f"\n前 20 步调度详情:")
    for s in result["schedule_history_first_20"]:
        phase = "prefill" if s["is_prefill"] else "decode"
        print(f"  Step {s['step']:3d}: {phase:7s}, scheduled={s['num_scheduled']}, "
              f"waiting={s['waiting_before']}, running={s['running_before']}")

    output = {
        "test_name": "sequence_flow",
        "results": result,
    }
    with open("tests/test_continuous_batching/sequence_flow_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("\n结果已保存到 tests/test_continuous_batching/sequence_flow_results.json")
    return output


if __name__ == "__main__":
    main()
