#!/usr/bin/env python3
"""
KV Cache 量化显存对比（不使用 flash_attn）

对比 FP16 / INT8(fused) / FP8(dequant+manual) 的实际显存占用。
每个配置在独立子进程中运行，避免 CUDA 缓存分配器干扰。

INT8 使用 fused_dequant_attention kernel（无中间张量）。
FP8 使用 dequant_kvcache_fp8 + 手动 PyTorch attention（无 flash_attn 依赖）。
FP16 baseline 使用手动 PyTorch attention。
"""

import json
import math
import subprocess
import sys

PROJECT_ROOT = "/home/u22/ai_projects/code/nano-vllm"
MODEL_PATH = "/home/u22/ai_projects/Qwen3-0.6B"

# ---------------------------------------------------------------------------
# FP16 baseline: manual attention, no flash_attn
# ---------------------------------------------------------------------------
SCRIPT_FP16 = '''
import sys, json, math, torch
sys.path.insert(0, {project_root!r})

context_length = {context_length}
batch_size = {batch_size}
num_kv_heads = {num_kv_heads}
head_dim = {head_dim}
block_size = {block_size}

D = num_kv_heads * head_dim
dtype = torch.bfloat16
softmax_scale = head_dim ** -0.5
num_blocks_per_seq = math.ceil(context_length / block_size)
num_blocks = num_blocks_per_seq * batch_size + 4
max_blocks_per_seq = num_blocks_per_seq + 1

# FP16 KV cache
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
_ = manual_decode_attn(q, k_cache, v_cache, block_tables, context_lens, softmax_scale, block_size, num_kv_heads, head_dim)
torch.cuda.synchronize()

# Measure
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
o = manual_decode_attn(q, k_cache, v_cache, block_tables, context_lens, softmax_scale, block_size, num_kv_heads, head_dim)
torch.cuda.synchronize()

cache_mb = k_cache.nelement() * k_cache.element_size() * 2 / 1024**2
peak_mb = torch.cuda.max_memory_allocated() / 1024**2
result = {{"peak_mb": round(peak_mb, 2), "cache_mb": round(cache_mb, 2)}}
print("__RESULT__" + json.dumps(result))
'''

# ---------------------------------------------------------------------------
# INT8: fused dequant attention (no intermediate tensors)
# ---------------------------------------------------------------------------
SCRIPT_INT8 = '''
import sys, json, math, torch
sys.path.insert(0, {project_root!r})
from fused_dequant_attention.fused_kernel import fused_dequant_attention

context_length = {context_length}
batch_size = {batch_size}
num_kv_heads = {num_kv_heads}
head_dim = {head_dim}
block_size = {block_size}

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

# Warmup (Triton JIT)
_ = fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale, block_tables, context_lens, softmax_scale, block_size)
torch.cuda.synchronize()

# Measure
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
o = fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale, block_tables, context_lens, softmax_scale, block_size)
torch.cuda.synchronize()

cache_mb = k_cache.nelement() * k_cache.element_size() * 2 / 1024**2
scale_mb = k_scale.nelement() * k_scale.element_size() * 2 / 1024**2
peak_mb = torch.cuda.max_memory_allocated() / 1024**2
result = {{"peak_mb": round(peak_mb, 2), "cache_mb": round(cache_mb, 2), "scale_mb": round(scale_mb, 2)}}
print("__RESULT__" + json.dumps(result))
'''

# ---------------------------------------------------------------------------
# FP8: dequant + manual attention (no flash_attn)
# ---------------------------------------------------------------------------
SCRIPT_FP8 = '''
import sys, json, math, torch
sys.path.insert(0, {project_root!r})
from nanovllm.layers.kv_quant import dequant_kvcache_fp8

context_length = {context_length}
batch_size = {batch_size}
num_kv_heads = {num_kv_heads}
head_dim = {head_dim}
block_size = {block_size}
quant_format = {quant_format!r}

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
k_d = dequant_kvcache_fp8(k_cache, k_scale, num_kv_heads, head_dim, format=quant_format, dtype=dtype)
v_d = dequant_kvcache_fp8(v_cache, v_scale, num_kv_heads, head_dim, format=quant_format, dtype=dtype)
_ = manual_decode_attn(q, k_d, v_d, block_tables, context_lens, softmax_scale, block_size, num_kv_heads, head_dim)
torch.cuda.synchronize()
del k_d, v_d
torch.cuda.empty_cache()

# Measure
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

k_dequant = dequant_kvcache_fp8(k_cache, k_scale, num_kv_heads, head_dim, format=quant_format, dtype=dtype)
v_dequant = dequant_kvcache_fp8(v_cache, v_scale, num_kv_heads, head_dim, format=quant_format, dtype=dtype)
o = manual_decode_attn(q, k_dequant, v_dequant, block_tables, context_lens, softmax_scale, block_size, num_kv_heads, head_dim)
torch.cuda.synchronize()

cache_mb = k_cache.nelement() * k_cache.element_size() * 2 / 1024**2
scale_mb = k_scale.nelement() * k_scale.element_size() * 2 / 1024**2
dequant_mb = k_dequant.nelement() * k_dequant.element_size() * 2 / 1024**2
peak_mb = torch.cuda.max_memory_allocated() / 1024**2
result = {{
    "peak_mb": round(peak_mb, 2),
    "cache_mb": round(cache_mb, 2),
    "scale_mb": round(scale_mb, 2),
    "dequant_temp_mb": round(dequant_mb, 2),
}}
print("__RESULT__" + json.dumps(result))
'''


def run_script(script_template, context_length, batch_size, num_kv_heads, head_dim, block_size,
               quant_format=None, timeout=300):
    """Run a measurement script in an isolated subprocess."""
    fmt = {
        "project_root": PROJECT_ROOT,
        "context_length": context_length,
        "batch_size": batch_size,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "block_size": block_size,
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
    print("KV Cache 量化显存对比（不使用 flash_attn）")
    print("=" * 80)

    batch_size = 8
    num_kv_heads = 8
    head_dim = 128
    block_size = 256
    context_lengths = [64, 128, 256, 512, 1024]

    print(f"Config: batch_size={batch_size}, num_kv_heads={num_kv_heads}, "
          f"head_dim={head_dim}, block_size={block_size}")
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
                           quant_format=qf)
            if "error" in r:
                print(f"  {name}: ERROR - {r['error'][:150]}")
                row[fmt] = {"error": r["error"][:100]}
            else:
                row[fmt] = r
                print(f"  {name}: peak={r['peak_mb']:.2f} MB, cache={r['cache_mb']:.2f} MB"
                      + (f", scale={r.get('scale_mb', 0):.2f} MB" if r.get('scale_mb') else "")
                      + (f", dequant_tmp={r.get('dequant_temp_mb', 0):.2f} MB" if r.get('dequant_temp_mb') else ""))

        all_results.append(row)

    # Print comparison table
    print()
    print("=" * 100)
    print("Peak Memory Comparison (MB)")
    print("=" * 100)
    header = f"{'Ctx Len':>8}  {'FP16':>10}  {'INT8(fused)':>12}  {'FP8_e4m3':>10}  {'FP8_e5m2':>10}  {'INT8 savings':>13}"
    print(header)
    print("-" * 100)

    for row in all_results:
        ctx = row["context_length"]
        fp16 = row.get("fp16", {}).get("peak_mb", 0)
        int8 = row.get("int8", {}).get("peak_mb", 0)
        fp8_e4 = row.get("fp8_e4m3", {}).get("peak_mb", 0)
        fp8_e5 = row.get("fp8_e5m2", {}).get("peak_mb", 0)
        savings = (1 - int8 / fp16) * 100 if fp16 > 0 and int8 > 0 else 0
        print(f"{ctx:>8}  {fp16:>10.2f}  {int8:>12.2f}  {fp8_e4:>10.2f}  {fp8_e5:>10.2f}  {savings:>12.1f}%")

    # Save
    output = {
        "test_name": "kv_quant_memory_no_flashattn",
        "description": "Memory comparison without flash_attn. INT8 uses fused kernel, FP8 uses dequant+manual attention.",
        "batch_size": batch_size,
        "block_size": block_size,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "dtype": "bfloat16",
        "results": all_results,
    }
    with open("tests/test_kv_quant_memory_no_flashattn_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\nResults saved to tests/test_kv_quant_memory_no_flashattn_results.json")
    return output


if __name__ == "__main__":
    main()
