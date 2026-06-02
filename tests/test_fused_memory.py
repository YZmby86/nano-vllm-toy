#!/usr/bin/env python3
"""
Fused Dequant Attention Memory Savings Test

Compares peak GPU memory for three attention paths:
  1. Baseline: FP16 KV cache + flash_attn_with_kvcache (no quantization)
  2. Unfused INT8: INT8 cache + dequant_kvcache() + flash_attn_with_kvcache (current wasteful path)
  3. Fused INT8: INT8 cache + fused_dequant_attention (memory-efficient, no temporaries)

Each measurement runs in an isolated subprocess so PyTorch's caching allocator
cannot reuse freed memory between measurements.
"""

import json
import math
import subprocess
import sys


# ---------------------------------------------------------------------------
# Subprocess script templates — one per measurement to ensure full isolation
# ---------------------------------------------------------------------------

BASELINE_SCRIPT = '''
import sys, json, math
import torch
sys.path.insert(0, "/home/u22/ai_projects/code/nano-vllm")
from flash_attn import flash_attn_with_kvcache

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

# FP16 baseline cache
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

# Warmup
_ = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                             cache_seqlens=context_lens, block_table=block_tables,
                             softmax_scale=softmax_scale, causal=True)
torch.cuda.synchronize()

# Measure
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                             cache_seqlens=context_lens, block_table=block_tables,
                             softmax_scale=softmax_scale, causal=True)
torch.cuda.synchronize()

cache_mb = k_cache.nelement() * k_cache.element_size() * 2 / 1024**2
peak_mb = torch.cuda.max_memory_allocated() / 1024**2
result = {{"peak_mb": round(peak_mb, 2), "cache_mb": round(cache_mb, 2), "method": "baseline_fp16"}}
print("__RESULT__" + json.dumps(result))
'''

UNFUSED_SCRIPT = '''
import sys, json, math
import torch
sys.path.insert(0, "/home/u22/ai_projects/code/nano-vllm")
from flash_attn import flash_attn_with_kvcache
from nanovllm.layers.kv_quant import dequant_kvcache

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

# INT8 quantized cache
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

# Warmup (dequant + flash_attn)
k_d = dequant_kvcache(k_cache, k_scale, num_kv_heads, head_dim, dtype)
v_d = dequant_kvcache(v_cache, v_scale, num_kv_heads, head_dim, dtype)
_ = flash_attn_with_kvcache(q.unsqueeze(1), k_d, v_d,
                             cache_seqlens=context_lens, block_table=block_tables,
                             softmax_scale=softmax_scale, causal=True)
torch.cuda.synchronize()
del k_d, v_d
torch.cuda.empty_cache()

# Measure
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

k_dequant = dequant_kvcache(k_cache, k_scale, num_kv_heads, head_dim, dtype)
v_dequant = dequant_kvcache(v_cache, v_scale, num_kv_heads, head_dim, dtype)
o = flash_attn_with_kvcache(q.unsqueeze(1), k_dequant, v_dequant,
                             cache_seqlens=context_lens, block_table=block_tables,
                             softmax_scale=softmax_scale, causal=True)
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
    "method": "unfused_int8"
}}
print("__RESULT__" + json.dumps(result))
'''

FUSED_SCRIPT = '''
import sys, json, math
import torch
sys.path.insert(0, "/home/u22/ai_projects/code/nano-vllm")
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

# INT8 quantized cache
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

# Warmup (Triton JIT compilation)
_ = fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale,
                             block_tables, context_lens, softmax_scale, block_size)
torch.cuda.synchronize()

# Measure
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

o = fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale,
                             block_tables, context_lens, softmax_scale, block_size)
torch.cuda.synchronize()

cache_mb = k_cache.nelement() * k_cache.element_size() * 2 / 1024**2
scale_mb = k_scale.nelement() * k_scale.element_size() * 2 / 1024**2
score_buf_mb = batch_size * num_kv_heads * context_length * 4 / 1024**2
peak_mb = torch.cuda.max_memory_allocated() / 1024**2
result = {{
    "peak_mb": round(peak_mb, 2),
    "cache_mb": round(cache_mb, 2),
    "scale_mb": round(scale_mb, 2),
    "score_buf_mb": round(score_buf_mb, 2),
    "method": "fused_int8"
}}
print("__RESULT__" + json.dumps(result))
'''


def run_script(script_template, context_length, batch_size, num_kv_heads, head_dim, block_size, timeout=300):
    """Run a measurement script in an isolated subprocess."""
    script = script_template.format(
        context_length=context_length,
        batch_size=batch_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
    )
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
    print("Fused Dequant Attention Memory Savings Test")
    print("=" * 80)

    batch_size = 1
    num_kv_heads = 8
    head_dim = 128
    block_size = 256

    context_lengths = [256, 512, 1024, 2048, 4096, 8192]

    print(f"Config: batch_size={batch_size}, num_kv_heads={num_kv_heads}, "
          f"head_dim={head_dim}, block_size={block_size}")
    print(f"Each measurement runs in a separate subprocess for full memory isolation.")
    print()

    results = []

    for ctx_len in context_lengths:
        print(f"context_length={ctx_len}:")

        baseline = run_script(BASELINE_SCRIPT, ctx_len, batch_size, num_kv_heads, head_dim, block_size)
        unfused = run_script(UNFUSED_SCRIPT, ctx_len, batch_size, num_kv_heads, head_dim, block_size)
        fused = run_script(FUSED_SCRIPT, ctx_len, batch_size, num_kv_heads, head_dim, block_size)

        if "error" in baseline:
            print(f"  Baseline error: {baseline['error'][:200]}")
            continue
        if "error" in unfused:
            print(f"  Unfused error: {unfused['error'][:200]}")
            continue
        if "error" in fused:
            print(f"  Fused error: {fused['error'][:200]}")
            continue

        num_blocks = math.ceil(ctx_len / block_size) * batch_size + 4
        savings_mb = unfused["peak_mb"] - fused["peak_mb"]
        savings_pct = savings_mb / unfused["peak_mb"] * 100 if unfused["peak_mb"] > 0 else 0

        r = {
            "context_length": ctx_len,
            "num_blocks": num_blocks,
            "baseline_peak_mb": baseline["peak_mb"],
            "unfused_peak_mb": unfused["peak_mb"],
            "fused_peak_mb": fused["peak_mb"],
            "cache_mb": fused["cache_mb"],
            "scale_mb": fused["scale_mb"],
            "dequant_temp_mb": unfused.get("dequant_temp_mb", 0),
            "score_buf_mb": fused.get("score_buf_mb", 0),
            "unfused_overhead_mb": round(unfused["peak_mb"] - baseline["peak_mb"], 2),
            "fused_savings_vs_unfused_mb": round(savings_mb, 2),
            "fused_savings_vs_unfused_pct": round(savings_pct, 1),
        }
        results.append(r)

        print(f"  Baseline: {baseline['peak_mb']:.2f} MB | "
              f"Unfused: {unfused['peak_mb']:.2f} MB | "
              f"Fused: {fused['peak_mb']:.2f} MB | "
              f"Savings: {savings_mb:.2f} MB ({savings_pct:.1f}%)")

    # Print comparison table
    print()
    print("=" * 130)
    print("Results")
    print("=" * 130)
    header = (f"{'Ctx Len':>8}  {'Blocks':>6}  {'Cache':>8}  {'Scales':>8}  "
              f"{'Dequant':>8}  {'Score':>8}  {'Baseline':>10}  {'Unfused':>10}  "
              f"{'Fused':>10}  {'Savings':>10}  {'Savings':>8}")
    print(header)
    subheader = (f"{'':>8}  {'':>6}  {'(MB)':>8}  {'(MB)':>8}  "
                 f"{'Tmp(MB)':>8}  {'Buf(MB)':>8}  {'Peak(MB)':>10}  {'Peak(MB)':>10}  "
                 f"{'Peak(MB)':>10}  {'vs Unfused':>10}  {'%':>8}")
    print(subheader)
    print("-" * 130)

    for r in results:
        print(f"{r['context_length']:>8}  {r['num_blocks']:>6}  {r['cache_mb']:>8.2f}  "
              f"{r['scale_mb']:>8.2f}  {r['dequant_temp_mb']:>8.2f}  {r['score_buf_mb']:>8.3f}  "
              f"{r['baseline_peak_mb']:>10.2f}  {r['unfused_peak_mb']:>10.2f}  "
              f"{r['fused_peak_mb']:>10.2f}  {r['fused_savings_vs_unfused_mb']:>10.2f}  "
              f"{r['fused_savings_vs_unfused_pct']:>7.1f}%")

    # Print analysis
    if results:
        print()
        print("=" * 80)
        print("Analysis")
        print("=" * 80)
        r = results[-1]  # Use largest context for summary
        ctx = r["context_length"]
        print(f"  At ctx={ctx} (largest test):")
        print(f"    Unfused INT8 peak: {r['unfused_peak_mb']:.1f} MB "
              f"(+{r['unfused_overhead_mb']:.1f} MB over baseline from dequant temporaries)")
        print(f"    Fused INT8 peak:   {r['fused_peak_mb']:.1f} MB "
              f"({r['baseline_peak_mb'] - r['fused_peak_mb']:.1f} MB LESS than baseline)")
        print(f"    Savings:           {r['fused_savings_vs_unfused_mb']:.1f} MB "
              f"({r['fused_savings_vs_unfused_pct']:.1f}% reduction vs unfused)")
        print()
        print("  Root cause: dequant_kvcache() allocates full-size FP16/BF16 temporary")
        print("  tensors for the ENTIRE KV cache on every forward pass. Since quantization")
        print("  allows ~2x more blocks, these temporaries are LARGER than a non-quantized")
        print("  cache, completely negating the quantization memory savings.")
        print()
        print("  Solution: fused_dequant_attention dequantizes INT8 inline during attention,")
        print("  eliminating the large temporaries. Only a tiny score buffer is needed.")

    # Save results
    output = {
        "test_name": "fused_dequant_memory_savings",
        "description": "Memory comparison: baseline FP16 vs unfused INT8 vs fused INT8 attention. "
                       "Each measurement in isolated subprocess.",
        "batch_size": batch_size,
        "block_size": block_size,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "dtype": "bfloat16",
        "context_lengths": context_lengths,
        "results": results,
    }
    with open("tests/test_fused_memory_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print()
    print("Results saved to tests/test_fused_memory_results.json")
    return output


if __name__ == "__main__":
    main()
