#!/usr/bin/env python3
"""Chunked Prefill 性能对比 — 多层级完整测试 (subprocess隔离)"""

import json, os, time, sys, subprocess, shlex

# ============================================================
# Bench worker — runs inside subprocess
# ============================================================

WORKER_SCRIPT = r"""
import json, os, time, sys
from random import randint, seed
from nanovllm import LLM, SamplingParams
from nanovllm.engine.sequence import SequenceStatus
from nanovllm.engine.scheduler import Scheduler

class Metrics:
    def __init__(self):
        self.prefill_steps = 0
        self.prefill_tokens = 0
        self.decode_steps = 0
        self.decode_seqs = 0
        self.prefill_detail = []
        self.seq_first_decode = {}
        self.chunked_seq_ids = set()
        self.step_count = 0

    def on_schedule(self, seqs, is_prefill, scheduler):
        if not is_prefill:
            return
        self.prefill_steps += 1
        self.prefill_tokens += sum(s.num_scheduled_tokens for s in seqs)
        step = []
        for s in seqs:
            is_chunk = (s.num_cached_tokens + s.num_scheduled_tokens < s.num_tokens)
            if is_chunk:
                self.chunked_seq_ids.add(s.seq_id)
            step.append({"seq_id": s.seq_id, "cached": s.num_cached_tokens,
                         "scheduled": s.num_scheduled_tokens, "total": s.num_tokens,
                         "is_chunk": is_chunk})
        self.prefill_detail.append(step)

    def on_postprocess(self, seqs, is_prefill):
        for s in seqs:
            if s.seq_id not in self.seq_first_decode and \
               s.status in (SequenceStatus.RUNNING, SequenceStatus.FINISHED):
                self.seq_first_decode[s.seq_id] = self.step_count
        if not is_prefill:
            self.decode_steps += 1
            self.decode_seqs += len(seqs)
        self.step_count += 1

params = json.loads(sys.argv[1])
seed(123)
metrics = Metrics()

orig_schedule = Scheduler.schedule
orig_postprocess = Scheduler.postprocess

def new_schedule(self):
    seqs, is_prefill = orig_schedule(self)
    metrics.on_schedule(seqs, is_prefill, self)
    return seqs, is_prefill

def new_postprocess(self, seqs, token_ids, is_prefill):
    result = orig_postprocess(self, seqs, token_ids, is_prefill)
    metrics.on_postprocess(seqs, is_prefill)
    return result

Scheduler.schedule = new_schedule
Scheduler.postprocess = new_postprocess

try:
    path = os.path.expanduser("/home/u22/ai_projects/Qwen3-0.6B/")
    budget = params["budget"]
    max_model_len = max(budget, params["long_len"] + 128)
    llm = LLM(path, enforce_eager=True, max_model_len=max_model_len,
              max_num_batched_tokens=budget)

    long_prompts = [[randint(0, 10000) for _ in range(params["long_len"])]
                    for _ in range(params["long_count"])]
    short_prompts = [[randint(0, 10000) for _ in range(randint(params["short_min"], params["short_max"]))]
                     for _ in range(params["short_count"])]
    all_prompts = long_prompts + short_prompts
    sps = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=16)
           for _ in all_prompts]

    llm.generate(["warmup"], SamplingParams(max_tokens=5), use_tqdm=False)

    t0 = time.perf_counter()
    outputs = llm.generate(all_prompts, sps, use_tqdm=False)
    elapsed = time.perf_counter() - t0
    total_out = sum(len(o["token_ids"]) for o in outputs)
finally:
    Scheduler.schedule = orig_schedule
    Scheduler.postprocess = orig_postprocess
    llm.exit()

n_prefill = max(metrics.prefill_steps - 1, 0)
test_steps = metrics.prefill_detail[1:]
utilization = (metrics.prefill_tokens / max(n_prefill * budget, 1)) * 100

short_ids = set()
for step in test_steps:
    for info in step:
        if info["total"] < 100 or info["total"] < params["long_len"] // 2:
            short_ids.add(info["seq_id"])
delays = [metrics.seq_first_decode.get(sid, -1) for sid in sorted(short_ids)]
valid_delays = [d for d in delays if d > 0]
avg_short_delay = sum(valid_delays) / max(len(valid_delays), 1)

result = {
    "config": params,
    "summary": {
        "total_out_tokens": total_out,
        "elapsed_sec": round(elapsed, 4),
        "throughput_tok_s": round(total_out / elapsed, 1) if elapsed > 0 else 0,
        "prefill_steps": n_prefill,
        "prefill_utilization_pct": round(utilization, 1),
        "decode_steps": metrics.decode_steps,
        "chunked_seq_count": len(metrics.chunked_seq_ids),
        "avg_short_delay_steps": round(avg_short_delay, 1),
    },
    "prefill_detail": test_steps,
    "short_decode_delay": {"short_ids": sorted(short_ids), "delays": delays,
                           "avg": round(avg_short_delay, 1)},
}
print(json.dumps(result))
"""


# ============================================================
# Scenarios
# ============================================================

SCENARIOS = {
    "tiny":   dict(long_count=4,  long_len=300, short_count=8,  short_min=40, short_max=60),
    "medium": dict(long_count=8,  long_len=300, short_count=16, short_min=40, short_max=60),
    "large":  dict(long_count=16, long_len=300, short_count=32, short_min=40, short_max=60),
}

BUDGETS = [512, 1024, 2048]


# ============================================================
# Report builder
# ============================================================

def build_report(results):
    lines = []
    lines.append("# Chunked Prefill 性能测试报告\n")
    lines.append(f"**测试时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"**模型**: Qwen3-0.6B, 单 GPU, enforce_eager=True\n")
    lines.append(f"**负载**: 长序列 300 tokens, 短序列 40-60 tokens, max_tokens=16, ignore_eos\n")
    lines.append("")

    # Head-to-head table per scale
    for scale_name in ["tiny", "medium", "large"]:
        sc = SCENARIOS[scale_name]
        lines.append(f"## {scale_name.upper()} ({sc['long_count']}长 + {sc['short_count']}短)\n")
        header = "| budget | Prefill Steps | 利用率 | Chunked | 短序列延迟 | 吞吐(tok/s) |"
        sep    = "|--------|--------------|--------|---------|-----------|------------|"
        lines.append(header)
        lines.append(sep)
        for budget in BUDGETS:
            key = f"{scale_name}_b{int(budget)}"
            if key not in results:
                continue
            r = results[key]["summary"]
            lines.append(f"| {budget} | {r['prefill_steps']} | {r['prefill_utilization_pct']}% | "
                         f"{r['chunked_seq_count']} | {r['avg_short_delay_steps']} steps | "
                         f"{r['throughput_tok_s']} |")
        lines.append("")

    # Detail per test
    lines.append("## 详细 Prefill 步骤\n")
    for key in sorted(results.keys()):
        r = results[key]
        s = r["summary"]
        c = r["config"]
        lines.append(f"### {key}\n")
        lines.append(f"- {c['long_count']}长×{c['long_len']}t + "
                     f"{c['short_count']}短×{c['short_max']}t, budget={c['budget']}")
        lines.append(f"- Prefill steps={s['prefill_steps']}, "
                     f"util={s['prefill_utilization_pct']}%, "
                     f"chunked={s['chunked_seq_count']}, "
                     f"delay={s['avg_short_delay_steps']}s, "
                     f"throughput={s['throughput_tok_s']}tok/s\n")
        detail = r["prefill_detail"]
        if detail:
            lines.append("```")
            for i, step in enumerate(detail):
                total_t = sum(info["scheduled"] for info in step)
                chunked = [f"seq{info['seq_id']}" for info in step if info["is_chunk"]]
                cstr = f"  CHUNKED: {chunked}" if chunked else ""
                lines.append(f"Step {i+1}: {total_t:4d}t, {len(step)} seqs{cstr}")
                for info in step:
                    tag = "S" if info["total"] < 100 else "L"
                    st = "CHUNK" if info["is_chunk"] else "OK"
                    lines.append(f"  seq{info['seq_id']:3d}({tag}) "
                                 f"{info['cached']:3d}+{info['scheduled']:3d}/{info['total']:3d} [{st}]")
            lines.append("```\n")

    return "\n".join(lines)


# ============================================================
# Main
# ============================================================

def run_one(params, label):
    venv = os.path.expanduser("/home/u22/ai_projects/.venv/bin/python")
    cmd = [venv, "-c", WORKER_SCRIPT, json.dumps(params)]
    print(f"  [{label}] ", end="", flush=True)
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                             cwd=os.path.dirname(os.path.abspath(__file__)) + "/..")
        for line in out.stdout.strip().split("\n"):
            if line.startswith("{"):
                r = json.loads(line)
                s = r["summary"]
                print(f"steps={s['prefill_steps']} util={s['prefill_utilization_pct']}% "
                      f"chunked={s['chunked_seq_count']} thr={s['throughput_tok_s']}tok/s")
                return r
        print(f"FAILED (no JSON)\nSTDERR: {out.stderr[:300]}")
    except subprocess.TimeoutExpired:
        print("TIMEOUT")
    except Exception as e:
        print(f"ERROR: {e}")
    return None


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "bench_results")
    os.makedirs(out_dir, exist_ok=True)

    all_results = {}

    for scale_name, sc in SCENARIOS.items():
        for budget in BUDGETS:
            params = {**sc, "budget": int(budget)}
            label = f"{scale_name}_b{int(budget)}"
            r = run_one(params, label)
            if r:
                all_results[label] = r

    # Save JSON
    json_path = os.path.join(out_dir, "chunked_prefill_bench.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nJSON → {json_path}")

    # Build + save report
    md = build_report(all_results)
    md_path = os.path.join(out_dir, "chunked_prefill_report.md")
    with open(md_path, "w") as f:
        f.write(md)
    print(f"Report → {md_path}")

    # Print report
    print("\n" + md)


if __name__ == "__main__":
    main()
