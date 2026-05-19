#!/usr/bin/env python3
"""
抢占策略验证测试

验证 _select_preempt_target() 的最短作业优先策略：
- Monkey-patch 记录每次抢占选择
- 验证被选中的序列确实是当前 running 中剩余 tokens 最少的
- 验证被抢占序列被放回 waiting 队列头部
"""

import gc
import time
import json
import torch
from random import randint, seed
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler


def test_preemption_strategy(model_path, num_seqs=16, max_input_len=128, max_output_len=64):
    """测试抢占策略是否符合最短作业优先"""
    seed(0)

    # 记录抢占决策
    preemption_decisions = []

    original_select = Scheduler._select_preempt_target
    original_preempt = Scheduler.preempt

    def patched_select(self):
        target = original_select(self)

        if target is not None:
            # 记录所有 running 序列的状态
            running_snapshot = []
            for seq in self.running:
                remaining = seq.max_tokens - seq.num_completion_tokens
                running_snapshot.append({
                    "seq_id": seq.seq_id,
                    "num_tokens": seq.num_tokens,
                    "num_completion_tokens": seq.num_completion_tokens,
                    "max_tokens": seq.max_tokens,
                    "remaining_tokens": remaining,
                })

            # 验证选择是否正确（应该是 remaining_tokens 最小的）
            min_remaining = min(s["remaining_tokens"] for s in running_snapshot)
            is_optimal = (target.max_tokens - target.num_completion_tokens) == min_remaining

            preemption_decisions.append({
                "step": len(preemption_decisions),
                "target_seq_id": target.seq_id,
                "target_remaining": target.max_tokens - target.num_completion_tokens,
                "min_remaining_in_running": min_remaining,
                "is_optimal_choice": is_optimal,
                "num_running": len(running_snapshot),
                "running_snapshot": running_snapshot,
            })

        return target

    def patched_preempt(self, seq):
        # 验证被抢占序列是否被放回 waiting 头部
        waiting_before = len(self.waiting)
        original_preempt(self, seq)
        waiting_after = len(self.waiting)

        # 检查是否在头部
        if self.waiting:
            is_at_front = self.waiting[0].seq_id == seq.seq_id
        else:
            is_at_front = False

        # 更新最后一个决策记录
        if preemption_decisions:
            preemption_decisions[-1]["placed_at_front"] = is_at_front
            preemption_decisions[-1]["waiting_before"] = waiting_before
            preemption_decisions[-1]["waiting_after"] = waiting_after

    Scheduler._select_preempt_target = patched_select
    Scheduler.preempt = patched_preempt

    try:
        # 使用低显存限制以触发抢占
        llm = LLM(
            model_path,
            enforce_eager=True,
            max_model_len=1024,
            gpu_memory_utilization=0.5,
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

        # 分析结果
        optimal_count = sum(1 for d in preemption_decisions if d.get("is_optimal_choice", False))
        front_count = sum(1 for d in preemption_decisions if d.get("placed_at_front", False))

        result = {
            "num_seqs": num_seqs,
            "completed_seqs": len(outputs),
            "total_tokens": total_tokens,
            "duration": duration,
            "throughput": total_tokens / duration,
            "num_preemptions": len(preemption_decisions),
            "optimal_choices": optimal_count,
            "optimal_rate": optimal_count / len(preemption_decisions) * 100 if preemption_decisions else 0,
            "placed_at_front_count": front_count,
            "placed_at_front_rate": front_count / len(preemption_decisions) * 100 if preemption_decisions else 0,
            "decisions_first_20": preemption_decisions[:20],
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
        return {"error": str(e), "num_preemptions": len(preemption_decisions)}
    finally:
        Scheduler._select_preempt_target = original_select
        Scheduler.preempt = original_preempt


def main():
    print("=" * 60)
    print("抢占策略验证测试")
    print("=" * 60)

    model_path = "/home/u22/ai_projects/Qwen3-0.6B"

    print("\n测试抢占策略 (低显存限制，32 个请求)...")
    result = test_preemption_strategy(model_path)

    if "error" in result:
        print(f"  错误: {result['error']}")
    else:
        print(f"\n抢占统计:")
        print(f"  总抢占次数: {result['num_preemptions']}")
        print(f"  最优选择次数: {result['optimal_choices']} ({result['optimal_rate']:.1f}%)")
        print(f"  放回队列头部次数: {result['placed_at_front_count']} ({result['placed_at_front_rate']:.1f}%)")
        print(f"  完成请求数: {result['completed_seqs']}")
        print(f"  吞吐量: {result['throughput']:.2f} tok/s")

        print(f"\n前 20 次抢占决策:")
        for d in result["decisions_first_20"]:
            optimal = "OPTIMAL" if d.get("is_optimal_choice") else "SUBOPTIMAL"
            front = "FRONT" if d.get("placed_at_front") else "NOT_FRONT"
            print(f"  Decision {d['step']:3d}: target={d['target_seq_id']}, "
                  f"remaining={d['target_remaining']}, "
                  f"min_in_running={d['min_remaining_in_running']}, "
                  f"running={d['num_running']}, "
                  f"{optimal}, {front}")

    output = {
        "test_name": "preemption_strategy",
        "results": result,
    }
    with open("tests/test_preemptive_scheduling/preemption_strategy_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("\n结果已保存到 tests/test_preemptive_scheduling/preemption_strategy_results.json")
    return output


if __name__ == "__main__":
    main()
