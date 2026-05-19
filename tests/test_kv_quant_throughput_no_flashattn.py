#!/usr/bin/env python3
"""
KV Cache 量化吞吐量对比（不使用 flash_attn）

测量不同量化格式的 attention kernel 延迟。
每个配置在独立子进程中运行。

INT8 使用 fused_dequant_attention kernel。
FP8 使用 dequant + 手动 PyTorch attention。
FP16 baseline 使用手动 PyTorch attention。
"""

import json
import subprocess
import sys

PROJECT_ROOT = "/home/u22/ai_projects/code/nano-vllm"

# ---------------------------------------------------------------------------
# FP16 baseline: manual attention
# ---------------------------------------------------------------------------
SCRIPT_FP16 = '''
import sys, json, math, torch
sys.path.insert(0, {project_root!r})

batch_size = {batch_size}
num_kv_heads = {num_kv_heads}
head_dim = {head_dim}
block_size = {block_size}
context_length = {context_length}
num_warmup = {num_warmup}
num_iters = {num_iters}

D = num_kv_heads * head_dim
dtype = torch.bfloat16
softmax_scale = head_dim ** -0.5
num_blocks_per_seq = math.ceil(context_length / block_size)
num_blocks = num_blocks_per_seq * batch_size + 4
max_blocks_per_seq = num_blocks_per_seq + 1

k_cache = torch.empty(num_blocks, block_size, num_kv_heads, head_dim, dtype=dtype, device="cuda")
v_cache = torch.empty(num_blocks, block_size, num_kv_heads, head_dim, dtype=dtype, device="cuda")
k_cache.normal_(0, 0.01)
v_cache.normal_(0, 0.01)

block_tables = torch.full((batch_size, max_blocks_per_seq), -1, dtype=torch.int32, device="cuda")
block_counter = 0
for b in range(batch_size):
    for i in range(num_blocks_per_seq):
        block_tables[b, i] = block_counter
        block_counter += 1
context_lens = torch.tensor([context_length] * batch_size, dtype=torch.int32, device="cuda")
q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device="cuda")

def manual_decode_attn(q, k_cache, v_cache, block_tables, context_lens, softmax_scale, block_size, num_kv_heads, head_dim):
    batch_size = q.shape[0]
    out = torch.zeros(batch_size, 1, num_kv_heads, head_dim, dtype=torch.float32, device=q.device)
    for b in range(batch_size):
        ctx_len = context_lens[b].item()
        if ctx_len == 0: continue
        slots = []
        for i in range(block_tables.shape[1]):
            blk = block_tables[b, i].item()
            if blk < 0: break
            for p in range(block_size):
                if len(slots) >= ctx_len: break
                slots.append(blk * block_size + p)
        slot_t = torch.tensor(slots, device=q.device)
        k_seq = k_cache.reshape(-1, num_kv_heads, head_dim)[slot_t].float()
        v_seq = v_cache.reshape(-1, num_kv_heads, head_dim)[slot_t].float()
        q_b = q[b].float()
        scores = torch.einsum("hd,nhd->hn", q_b, k_seq) * softmax_scale
        attn = torch.softmax(scores, dim=-1)
        out[b, 0] = torch.einsum("hn,nhd->hd", attn, v_seq)
    return out.to(q.dtype)

# Warmup
for _ in range(num_warmup):
    _ = manual_decode_attn(q, k_cache, v_cache, block_tables, context_lens, softmax_scale, block_size, num_kv_heads, head_dim)
torch.cuda.synchronize()

# Measure with CUDA events
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
times = []
for _ in range(num_iters):
    start.record()
    _ = manual_decode_attn(q, k_cache, v_cache, block_tables, context_lens, softmax_scale, block_size, num_kv_heads, head_dim)
    end.record()
    torch.cuda.synchronize()
    times.append(start.elapsed_time(end))

avg_ms = sum(times) / len(times)
p50 = sorted(times)[len(times)//2]
result = {{"avg_ms": round(avg_ms, 3), "p50_ms": round(p50, 3), "min_ms": round(min(times), 3), "max_ms": round(max(times), 3)}}
print("__RESULT__" + json.dumps(result))
'''

# ---------------------------------------------------------------------------
# INT8: fused dequant attention
# ---------------------------------------------------------------------------
SCRIPT_INT8 = '''
import sys, json, math, torch
sys.path.insert(0, {project_root!r})
from fused_dequant_attention.fused_kernel import fused_dequant_attention

batch_size = {batch_size}
num_kv_heads = {num_kv_heads}
head_dim = {head_dim}
block_size = {block_size}
context_length = {context_length}
num_warmup = {num_warmup}
num_iters = {num_iters}

D = num_kv_heads * head_dim
dtype = torch.bfloat16
softmax_scale = head_dim ** -0.5
num_blocks_per_seq = math.ceil(context_length / block_size)
num_blocks = num_blocks_per_seq * batch_size + 4
max_blocks_per_seq = num_blocks_per_seq + 1

k_cache = torch.empty(num_blocks, block_size, D, dtype=torch.int8, device="cuda")
v_cache = torch.empty(num_blocks, block_size, D, dtype=torch.int8, device="cuda")
k_scale = torch.zeros(num_blocks, block_size, num_kv_heads, dtype=torch.float32, device="cuda")
v_scale = torch.zeros(num_blocks, block_size, num_kv_heads, dtype=torch.float32, device="cuda")
k_cache.random_(-10, 10)
v_cache.random_(-10, 10)
k_scale.fill_(0.01)
v_scale.fill_(0.01)

block_tables = torch.full((batch_size, max_blocks_per_seq), -1, dtype=torch.int32, device="cuda")
block_counter = 0
for b in range(batch_size):
    for i in range(num_blocks_per_seq):
        block_tables[b, i] = block_counter
        block_counter += 1
context_lens = torch.tensor([context_length] * batch_size, dtype=torch.int32, device="cuda")
q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device="cuda")

# Warmup (Triton JIT + iterations)
for _ in range(num_warmup):
    _ = fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale, block_tables, context_lens, softmax_scale, block_size)
torch.cuda.synchronize()

# Measure
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
times = []
for _ in range(num_iters):
    start.record()
    _ = fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale, block_tables, context_lens, softmax_scale, block_size)
    end.record()
    torch.cuda.synchronize()
    times.append(start.elapsed_time(end))

avg_ms = sum(times) / len(times)
p50 = sorted(times)[len(times)//2]
result = {{"avg_ms": round(avg_ms, 3), "p50_ms": round(p50, 3), "min_ms": round(min(times), 3), "max_ms": round(max(times), 3)}}
print("__RESULT__" + json.dumps(result))
'''

# ---------------------------------------------------------------------------
# FP8: dequant + manual attention
# ---------------------------------------------------------------------------
SCRIPT_FP8 = '''
import sys, json, math, torch
sys.path.insert(0, {project_root!r})
from nanovllm.layers.kv_quant import dequant_kvcache_fp8

batch_size = {batch_size}
num_kv_heads = {num_kv_heads}
head_dim = {head_dim}
block_size = {block_size}
context_length = {context_length}
quant_format = {quant_format!r}
num_warmup = {num_warmup}
num_iters = {num_iters}

D = num_kv_heads * head_dim
dtype = torch.bfloat16
softmax_scale = head_dim ** -0.5
num_blocks_per_seq = math.ceil(context_length / block_size)
num_blocks = num_blocks_per_seq * batch_size + 4
max_blocks_per_seq = num_blocks_per_seq + 1

if quant_format == "fp8_e4m3":
    cache_dtype = torch.float8_e4m3fn
else:
    cache_dtype = torch.float8_e5m2

k_cache = torch.empty(num_blocks, block_size, D, dtype=cache_dtype, device="cuda")
v_cache = torch.empty(num_blocks, block_size, D, dtype=cache_dtype, device="cuda")
k_scale = torch.zeros(num_blocks, block_size, num_kv_heads, dtype=torch.float32, device="cuda")
v_scale = torch.zeros(num_blocks, block_size, num_kv_heads, dtype=torch.float32, device="cuda")

block_tables = torch.full((batch_size, max_blocks_per_seq), -1, dtype=torch.int32, device="cuda")
block_counter = 0
for b in range(batch_size):
    for i in range(num_blocks_per_seq):
        block_tables[b, i] = block_counter
        block_counter += 1
context_lens = torch.tensor([context_length] * batch_size, dtype=torch.int32, device="cuda")
q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device="cuda")

def manual_decode_attn(q, k_dequant, v_dequant, block_tables, context_lens, softmax_scale, block_size, num_kv_heads, head_dim):
    batch_size = q.shape[0]
    out = torch.zeros(batch_size, 1, num_kv_heads, head_dim, dtype=torch.float32, device=q.device)
    for b in range(batch_size):
        ctx_len = context_lens[b].item()
        if ctx_len == 0: continue
        slots = []
        for i in range(block_tables.shape[1]):
            blk = block_tables[b, i].item()
            if blk < 0: break
            for p in range(block_size):
                if len(slots) >= ctx_len: break
                slots.append(blk * block_size + p)
        slot_t = torch.tensor(slots, device=q.device)
        k_seq = k_dequant.reshape(-1, num_kv_heads, head_dim)[slot_t].float()
        v_seq = v_dequant.reshape(-1, num_kv_heads, head_dim)[slot_t].float()
        q_b = q[b].float()
        scores = torch.einsum("hd,nhd->hn", q_b, k_seq) * softmax_scale
        attn = torch.softmax(scores, dim=-1)
        out[b, 0] = torch.einsum("hn,nhd->hd", attn, v_seq)
    return out.to(q.dtype)

# Warmup
for _ in range(num_warmup):
    k_d = dequant_kvcache_fp8(k_cache, k_scale, num_kv_heads, head_dim, format=quant_format, dtype=dtype)
    v_d = dequant_kvcache_fp8(v_cache, v_scale, num_kv_heads, head_dim, format=quant_format, dtype=dtype)
    _ = manual_decode_attn(q, k_d, v_d, block_tables, context_lens, softmax_scale, block_size, num_kv_heads, head_dim)
    del k_d, v_d
torch.cuda.synchronize()

# Measure (including dequant time)
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
times = []
for _ in range(num_iters):
    start.record()
    k_d = dequant_kvcache_fp8(k_cache, k_scale, num_kv_heads, head_dim, format=quant_format, dtype=dtype)
    v_d = dequant_kvcache_fp8(v_cache, v_scale, num_kv_heads, head_dim, format=quant_format, dtype=dtype)
    _ = manual_decode_attn(q, k_d, v_d, block_tables, context_lens, softmax_scale, block_size, num_kv_heads, head_dim)
    end.record()
    torch.cuda.synchronize()
    times.append(start.elapsed_time(end))
    del k_d, v_d

avg_ms = sum(times) / len(times)
p50 = sorted(times)[len(times)//2]
result = {{"avg_ms": round(avg_ms, 3), "p50_ms": round(p50, 3), "min_ms": round(min(times), 3), "max_ms": round(max(times), 3)}}
print("__RESULT__" + json.dumps(result))
'''


def run_script(script_template, context_length, batch_size, num_kv_heads, head_dim, block_size,
               quant_format=None, num_warmup=10, num_iters=100, timeout=300):
    """Run a measurement script in an isolated subprocess."""
    fmt = {
        "project_root": PROJECT_ROOT,
        "context_length": context_length,
        "batch_size": batch_size,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "block_size": block_size,
        "num_warmup": num_warmup,
        "num_iters": num_iters,
    }
    if quant_format:
        fmt["quant_format"] = quant_format
    script = script_template.format(**fmt)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=timeout,
    )
    for line in result.stdout.split("\n"):
        if line.startswith("__RESULT__"):
            return json.loads(line[len("__RESULT__"):])
    return {"error": result.stderr[-500:] if result.stderr else "unknown error"}


def main():
    print("=" * 80)
    print("KV Cache 量化吞吐量对比（不使用 flash_attn）")
    print("=" * 80)

    batch_size = 8
    num_kv_heads = 8
    head_dim = 128
    block_size = 256
    context_lengths = [64, 128, 256, 512, 1024]
    num_warmup = 10
    num_iters = 100

    print(f"Config: batch_size={batch_size}, num_kv_heads={num_kv_heads}, "
          f"head_dim={head_dim}, block_size={block_size}")
    print(f"Warmup: {num_warmup}, Iterations: {num_iters}")
    print()

    configurations = [
        ("fp16", "No quantization", SCRIPT_FP16),
        ("int8", "INT8 (fused)", SCRIPT_INT8),
        ("fp8_e4m3", "FP8_e4m3", SCRIPT_FP8),
        ("fp8_e5m2", "FP8_e5m2", SCRIPT_FP8),
    ]

    all_results = []

    for ctx_len in context_lengths:
        print(f"context_length={ctx_len}:")
        row = {"context_length": ctx_len}

        for fmt, name, script in configurations:
            qf = fmt if fmt.startswith("fp8") else None
            r = run_script(script, ctx_len, batch_size, num_kv_heads, head_dim, block_size,
                           quant_format=qf, num_warmup=num_warmup, num_iters=num_iters)
            if "error" in r:
                print(f"  {name}: ERROR - {r['error'][:150]}")
                row[fmt] = {"error": r["error"][:100]}
            else:
                row[fmt] = r
                print(f"  {name}: avg={r['avg_ms']:.3f} ms, p50={r['p50_ms']:.3f} ms")

        all_results.append(row)

    # Print comparison table
    print()
    print("=" * 100)
    print("Attention Latency Comparison (ms)")
    print("=" * 100)
    header = f"{'Ctx Len':>8}  {'FP16':>10}  {'INT8(fused)':>12}  {'FP8_e4m3':>10}  {'FP8_e5m2':>10}  {'INT8 vs FP16':>13}"
    print(header)
    print("-" * 100)

    for row in all_results:
        ctx = row["context_length"]
        fp16 = row.get("fp16", {}).get("avg_ms", 0)
        int8 = row.get("int8", {}).get("avg_ms", 0)
        fp8_e4 = row.get("fp8_e4m3", {}).get("avg_ms", 0)
        fp8_e5 = row.get("fp8_e5m2", {}).get("avg_ms", 0)
        ratio = int8 / fp16 if fp16 > 0 and int8 > 0 else 0
        print(f"{ctx:>8}  {fp16:>10.3f}  {int8:>12.3f}  {fp8_e4:>10.3f}  {fp8_e5:>10.3f}  {ratio:>12.2f}x")

    # Save
    output = {
        "test_name": "kv_quant_throughput_no_flashattn",
        "description": "Attention latency without flash_attn. INT8 uses fused kernel, FP8 uses dequant+manual attention.",
        "batch_size": batch_size,
        "block_size": block_size,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "dtype": "bfloat16",
        "num_warmup": num_warmup,
        "num_iters": num_iters,
        "results": all_results,
    }
    with open("tests/test_kv_quant_throughput_no_flashattn_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\nResults saved to tests/test_kv_quant_throughput_no_flashattn_results.json")
    return output


if __name__ == "__main__":
    main()
