#!/usr/bin/env python3
"""
Continuous Batching 测试 - 一键运行入口

依次运行所有连续批处理测试，收集结果写入 results.json
"""

import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from test_batching_throughput import main as test_throughput
from test_sequence_flow import main as test_flow
from test_mixed_workload import main as test_mixed


def main():
    print("=" * 60)
    print("Continuous Batching 测试套件")
    print("=" * 60)

    all_results = {}

    # 1. 吞吐量对比
    print("\n" + "=" * 60)
    print("[1/3] 批处理吞吐量对比")
    print("=" * 60)
    try:
        all_results["throughput"] = test_throughput()
    except Exception as e:
        print(f"吞吐量测试失败: {e}")
        all_results["throughput"] = {"error": str(e)}

    # 2. 序列生命周期跟踪
    print("\n" + "=" * 60)
    print("[2/3] 序列生命周期跟踪")
    print("=" * 60)
    try:
        all_results["sequence_flow"] = test_flow()
    except Exception as e:
        print(f"序列跟踪测试失败: {e}")
        all_results["sequence_flow"] = {"error": str(e)}

    # 3. 混合负载测试
    print("\n" + "=" * 60)
    print("[3/3] 混合负载测试")
    print("=" * 60)
    try:
        all_results["mixed_workload"] = test_mixed()
    except Exception as e:
        print(f"混合负载测试失败: {e}")
        all_results["mixed_workload"] = {"error": str(e)}

    # 汇总结果
    output = {
        "test_suite": "continuous_batching",
        "tests": all_results,
    }

    results_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("Continuous Batching 测试完成")
    print(f"汇总结果已保存到 {results_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
