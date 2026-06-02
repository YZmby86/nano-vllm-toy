#!/bin/bash

echo "=== Nano-vLLM 性能测试 ==="
echo "正在运行基础测试..."
uv run python - <<END
import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams


def main():
    seed(0)
    num_seqs = 8
    max_input_len = 64
    max_output_len = 64

    path = os.path.expanduser("/home/u22/ai_projects/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=256)

    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(20, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(20, max_output_len)) for _ in range(num_seqs)]

    llm.generate(["Warming up: "], SamplingParams())

    t1 = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t1 = time.time() - t1

    t2 = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False, batch_size=4)
    t2 = time.time() - t2

    total_tokens = sum(len(output["token_ids"]) for output in llm.generate(prompt_token_ids, sampling_params, use_tqdm=False))

    print("=" * 30)
    print("测试结果")
    print("=" * 30)
    print(f"总 tokens: {total_tokens}tok")
    print(f"原始版本: {t1:.2f}s")
    print(f"优化版本: {t2:.2f}s")
    improvement = (t1 - t2) / t1 * 100
    print(f"时间缩短: {improvement:.2f}%")
    print()
    print(f"原始吞吐量: {total_tokens/t1:.2f}tok/s")
    print(f"优化吞吐量: {total_tokens/t2:.2f}tok/s")
    print(f"性能提升: {improvement:.2f}%")


if __name__ == "__main__":
    main()
END

echo ""
echo "=== 测试完成 ==="
