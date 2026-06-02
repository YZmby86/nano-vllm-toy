#!/usr/bin/env python3
"""
KV Cache 量化精度正确性验证

验证 INT8/FP8_e4m3/FP8_e5m2 三种格式的量化-反量化往返精度，
以及 estimate_memory_savings 函数的计算正确性。
"""

import torch
import json
from nanovllm.layers.kv_quant import (
    store_kvcache_int8, dequant_kvcache,
    store_kvcache_fp8, dequant_kvcache_fp8,
    estimate_memory_savings,
)


def test_roundtrip_accuracy(quant_format, num_blocks=4, block_size=256, num_heads=8, head_dim=128):
    """测试量化-反量化往返精度"""
    device = torch.device("cuda")
    dtype = torch.float16

    # 构造随机 FP16 tensor
    torch.manual_seed(42)
    num_tokens = num_blocks * block_size
    key = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype, device=device)
    value = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype, device=device)

    # 创建 cache 和 scale tensor
    if quant_format == "int8":
        k_cache = torch.zeros(num_blocks, block_size, num_heads * head_dim, dtype=torch.int8, device=device)
        v_cache = torch.zeros(num_blocks, block_size, num_heads * head_dim, dtype=torch.int8, device=device)
    elif quant_format in ("fp8_e4m3", "fp8_e5m2"):
        if quant_format == "fp8_e4m3":
            fp8_dtype = torch.float8_e4m3fn
        else:
            fp8_dtype = torch.float8_e5m2
        k_cache = torch.zeros(num_blocks, block_size, num_heads * head_dim, dtype=fp8_dtype, device=device)
        v_cache = torch.zeros(num_blocks, block_size, num_heads * head_dim, dtype=fp8_dtype, device=device)
    else:
        raise ValueError(f"Unknown format: {quant_format}")

    k_scale = torch.zeros(num_blocks, block_size, num_heads, dtype=torch.float32, device=device)
    v_scale = torch.zeros(num_blocks, block_size, num_heads, dtype=torch.float32, device=device)

    # slot_mapping: 每个 token 对应一个 slot
    slot_mapping = torch.arange(num_tokens, device=device)

    # 量化存储
    if quant_format == "int8":
        store_kvcache_int8(key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping)
    else:
        store_kvcache_fp8(key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping, format=quant_format)

    # 反量化
    if quant_format == "int8":
        dequant_k = dequant_kvcache(k_cache, k_scale, num_heads, head_dim, dtype=dtype)
        dequant_v = dequant_kvcache(v_cache, v_scale, num_heads, head_dim, dtype=dtype)
    else:
        dequant_k = dequant_kvcache_fp8(k_cache, k_scale, num_heads, head_dim, format=quant_format, dtype=dtype)
        dequant_v = dequant_kvcache_fp8(v_cache, v_scale, num_heads, head_dim, format=quant_format, dtype=dtype)

    # 计算精度指标
    def compute_metrics(original, dequantized):
        # original: [num_tokens, num_heads, head_dim]
        # dequantized: [num_blocks, block_size, num_heads, head_dim]
        dequant_flat = dequantized.view(-1, num_heads, head_dim)[:num_tokens]

        mse = torch.mean((original.float() - dequant_flat.float()) ** 2).item()
        max_abs_err = torch.max(torch.abs(original.float() - dequant_flat.float())).item()

        # 余弦相似度
        orig_flat = original.float().reshape(-1)
        deq_flat = dequant_flat.float().reshape(-1)
        cos_sim = torch.nn.functional.cosine_similarity(orig_flat.unsqueeze(0), deq_flat.unsqueeze(0)).item()

        return {"mse": mse, "max_abs_error": max_abs_err, "cosine_similarity": cos_sim}

    k_metrics = compute_metrics(key, dequant_k)
    v_metrics = compute_metrics(value, dequant_v)

    return {"key": k_metrics, "value": v_metrics}


def test_estimate_memory_savings():
    """验证 estimate_memory_savings 函数的计算正确性"""
    num_hidden_layers = 24
    num_kv_heads = 8
    head_dim = 128
    block_size = 256
    num_blocks = 100

    # 无量化
    result_none = estimate_memory_savings(num_hidden_layers, num_kv_heads, head_dim, num_blocks, block_size, quant_format=None)

    # INT8
    result_int8 = estimate_memory_savings(num_hidden_layers, num_kv_heads, head_dim, num_blocks, block_size, quant_format='int8')

    # FP8
    result_fp8 = estimate_memory_savings(num_hidden_layers, num_kv_heads, head_dim, num_blocks, block_size, quant_format='fp8_e4m3')

    # 手动计算验证
    tokens = num_blocks * block_size
    expected_fp16_mb = 2 * num_hidden_layers * tokens * num_kv_heads * head_dim * 2 / (1024**2)
    expected_int8_data = 2 * num_hidden_layers * tokens * num_kv_heads * head_dim * 1
    expected_int8_scale = 2 * num_hidden_layers * tokens * num_kv_heads * 4
    expected_int8_mb = (expected_int8_data + expected_int8_scale) / (1024**2)

    checks = {
        "fp16_mb_correct": abs(result_none["fp16_mb"] - expected_fp16_mb) < 0.1,
        "int8_mb_correct": abs(result_int8["int8_mb"] - expected_int8_mb) < 0.1,
        "savings_positive": result_int8["savings_pct"] > 0,
        "savings_reasonable": 30 < result_int8["savings_pct"] < 60,
        "fp8_savings_similar": abs(result_fp8["savings_pct"] - result_int8["savings_pct"]) < 1.0,
    }

    return {
        "fp16_mb": result_none["fp16_mb"],
        "int8_mb": result_int8["int8_mb"],
        "int8_savings_pct": result_int8["savings_pct"],
        "fp8_mb": result_fp8["fp8_e4m3_mb"],
        "fp8_savings_pct": result_fp8["savings_pct"],
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def main():
    print("=" * 60)
    print("KV Cache 量化精度正确性验证")
    print("=" * 60)

    results = {}

    # 测试三种格式的往返精度
    for fmt in ["int8", "fp8_e4m3", "fp8_e5m2"]:
        print(f"\n测试 {fmt} 量化-反量化往返精度...")
        metrics = test_roundtrip_accuracy(fmt)
        print(f"  Key  - MSE: {metrics['key']['mse']:.6f}, "
              f"MaxErr: {metrics['key']['max_abs_error']:.4f}, "
              f"CosSim: {metrics['key']['cosine_similarity']:.6f}")
        print(f"  Value - MSE: {metrics['value']['mse']:.6f}, "
              f"MaxErr: {metrics['value']['max_abs_error']:.4f}, "
              f"CosSim: {metrics['value']['cosine_similarity']:.6f}")
        results[fmt] = metrics

    # 测试内存节省估算
    print("\n测试 estimate_memory_savings 函数...")
    savings = test_estimate_memory_savings()
    print(f"  FP16: {savings['fp16_mb']:.1f} MB")
    print(f"  INT8: {savings['int8_mb']:.1f} MB ({savings['int8_savings_pct']:.1f}% saved)")
    print(f"  FP8:  {savings['fp8_mb']:.1f} MB ({savings['fp8_savings_pct']:.1f}% saved)")
    print(f"  验证通过: {savings['all_passed']}")
    results["memory_savings"] = savings

    # 保存结果
    output = {
        "test_name": "kv_quant_correctness",
        "roundtrip_accuracy": results,
    }
    with open("tests/test_kv_quant/correctness_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("\n结果已保存到 tests/test_kv_quant/correctness_results.json")
    return output


if __name__ == "__main__":
    main()
