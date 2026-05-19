#!/usr/bin/env python3
"""
KV Cache 量化测试 - 一键运行入口

依次运行所有量化测试，收集结果写入 results.json
"""

import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from test_correctness import main as test_correctness
from test_memory_savings import main as test_memory
from test_throughput import main as test_throughput


def main():
    print("=" * 60)
    print("KV Cache 量化测试套件")
    print("=" * 60)

    all_results = {}

    # 1. 精度正确性测试
    print("\n" + "=" * 60)
    print("[1/3] 量化精度正确性验证")
    print("=" * 60)
    try:
        all_results["correctness"] = test_correctness()
    except Exception as e:
        print(f"精度测试失败: {e}")
        all_results["correctness"] = {"error": str(e)}

    # 2. 显存节省测试
    print("\n" + "=" * 60)
    print("[2/3] 显存节省测量")
    print("=" * 60)
    try:
        all_results["memory_savings"] = test_memory()
    except Exception as e:
        print(f"显存测试失败: {e}")
        all_results["memory_savings"] = {"error": str(e)}

    # 3. 吞吐量测试
    print("\n" + "=" * 60)
    print("[3/3] 吞吐量对比")
    print("=" * 60)
    try:
        all_results["throughput"] = test_throughput()
    except Exception as e:
        print(f"吞吐量测试失败: {e}")
        all_results["throughput"] = {"error": str(e)}

    # 汇总结果
    output = {
        "test_suite": "kv_quant",
        "tests": all_results,
    }

    results_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("KV Cache 量化测试完成")
    print(f"汇总结果已保存到 {results_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
