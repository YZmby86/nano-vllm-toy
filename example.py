import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    path = os.path.expanduser("/home/u22/ai_projects/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


def example_batch_size():
    path = os.path.expanduser("/home/u22/ai_projects/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    prompts = [
        "What is Python?",
        "Explain quantum computing.",
        "Write a haiku about AI.",
        "How does HTTPS work?",
        "List prime numbers under 50.",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for p in prompts
    ]
    sampling_params = SamplingParams(temperature=0.6, max_tokens=128)
    outputs = llm.generate(prompts, sampling_params, batch_size=2, use_tqdm=False)
    for output in outputs:
        print(f"[{len(output['token_ids'])} tokens] {output['text'][:80]}...")


def example_generate_stream():
    path = os.path.expanduser("/home/u22/ai_projects/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    prompts = [
        "Say hello in three languages.",
        "What is 2+2?",
        "Name a planet.",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for p in prompts
    ]
    sampling_params = SamplingParams(temperature=0.6, max_tokens=64)

    final = None
    for step_result, num_tokens in llm.generate_stream(prompts, sampling_params):
        if num_tokens == 0:
            final = step_result
        else:
            for seq_id, token_ids in step_result.items():
                partial = tokenizer.decode(token_ids)
                print(f"[seq={seq_id}] {partial[-30:] if len(partial) > 30 else partial}")

    print("\nFinal results:")
    for seq_id, output in sorted(final.items()):
        print(f"[seq={seq_id}] {output['text']}")


if __name__ == "__main__":
    main()
