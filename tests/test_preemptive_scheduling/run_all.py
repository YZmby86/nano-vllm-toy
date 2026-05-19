#!/usr/bin/env python3
"""
抢占式调度测试 - 一键运行入口

依次运行所有抢占式调度测试，收集结果写入 results.json
"""

import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from test_memory_pressure import main as test_pressure
from test_preemption_strategy import main as test_strategy
from test_block_manager import main as test_blocks


def main():
    print("=" * 60)
    print("抢占式调度测试套件")
    print("=" * 60)

    all_results = {}

    # 1. Block 管理测试（不需要 GPU）
    print("\n" + "=" * 60)
    print("[1/3] Block 管理 + Prefix Caching 测试")
    print("=" * 60)
    try:
        all_results["block_manager"] = test_blocks()
    except Exception as e:
        print(f"Block 管理测试失败: {e}")
        all_results["block_manager"] = {"error": str(e)}

    # 2. 显存压力测试
    print("\n" + "=" * 60)
    print("[2/3] 显存压力下的抢占行为测试")
    print("=" * 60)
    try:
        all_results["memory_pressure"] = test_pressure()
    except Exception as e:
        print(f"显存压力测试失败: {e}")
        all_results["memory_pressure"] = {"error": str(e)}

    # 3. 抢占策略验证
    print("\n" + "=" * 60)
    print("[3/3] 抢占策略验证测试")
    print("=" * 60)
    try:
        all_results["preemption_strategy"] = test_strategy()
    except Exception as e:
        print(f"抢占策略测试失败: {e}")
        all_results["preemption_strategy"] = {"error": str(e)}

    # 汇总结果
    output = {
        "test_suite": "preemptive_scheduling",
        "tests": all_results,
    }

    results_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("抢占式调度测试完成")
    print(f"汇总结果已保存到 {results_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
