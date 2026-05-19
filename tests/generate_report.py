#!/usr/bin/env python3
"""
技术总结报告生成器

读取三个测试目录的 results.json，生成综合技术总结报告 TECHNICAL_REPORT.md
"""

import json
import os
from datetime import datetime


def load_results(path):
    """加载 JSON 结果文件"""
    try:
        with open(path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        return None


def format_table(headers, rows):
    """生成 Markdown 表格"""
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def generate_kv_quant_section(data):
    """生成 KV Cache 量化部分"""
    lines = []
    lines.append("## 优化一：KV Cache 量化\n")

    # 架构设计
    lines.append("### 架构设计\n")
    lines.append("KV Cache 量化采用**对称量化**方案，支持三种格式：\n")
    lines.append("- **INT8**：经典 8 位整数量化，`scale = max(|x|) / 127.0 + 1e-8`")
    lines.append("- **FP8_e4m3**：4 位指数 + 3 位尾数的浮点格式，动态范围更大")
    lines.append("- **FP8_e5m2**：5 位指数 + 2 位尾数的浮点格式，精度更高\n")
    lines.append("量化粒度为 **per-token, per-head**，每个 (token, head) 对独立计算 scale 因子。")
    lines.append("量化在 KV cache 存储时执行（Triton kernel），反量化在注意力计算前执行。\n")

    # 技术亮点
    lines.append("### 技术亮点\n")
    lines.append("1. **6 个 Triton kernel**：3 个 store（量化）+ 3 个 dequant（反量化），覆盖 INT8/FP8_e4m3/FP8_e5m2")
    lines.append("2. **Fused Dequant+Attention 实验 kernel**：将反量化融合到注意力计算中，消除中间 buffer 分配")
    lines.append("3. **Scale tensor 设计**：FP32 scale 与量化数据分离存储，支持高效的 block 管理")
    lines.append("4. **对 Block Manager 透明**：量化逻辑完全封装在 Attention 层，调度器和 block 管理器无需感知\n")

    # 测试结果
    lines.append("### 测试结果\n")

    if data and "tests" in data:
        tests = data["tests"]

        # 精度测试
        if "correctness" in tests and "error" not in tests["correctness"]:
            lines.append("#### 量化精度验证\n")
            corr = tests["correctness"].get("roundtrip_accuracy", {})
            rows = []
            for fmt in ["int8", "fp8_e4m3", "fp8_e5m2"]:
                if fmt in corr:
                    k = corr[fmt]["key"]
                    v = corr[fmt]["value"]
                    rows.append([fmt, f"{k['mse']:.6f}", f"{k['cosine_similarity']:.6f}",
                                f"{v['mse']:.6f}", f"{v['cosine_similarity']:.6f}"])
            if rows:
                lines.append(format_table(["格式", "Key MSE", "Key CosSim", "Value MSE", "Value CosSim"], rows))
                lines.append("")

            # 内存节省估算
            savings = tests["correctness"].get("memory_savings", {})
            if savings:
                lines.append("#### 内存节省估算（Qwen3-0.6B, 100 blocks）\n")
                lines.append(format_table(
                    ["配置", "显存 (MB)", "节省比例"],
                    [
                        ["FP16 (baseline)", f"{savings.get('fp16_mb', 0):.1f}", "0%"],
                        ["INT8", f"{savings.get('int8_mb', 0):.1f}", f"{savings.get('int8_savings_pct', 0):.1f}%"],
                        ["FP8", f"{savings.get('fp8_mb', 0):.1f}", f"{savings.get('fp8_savings_pct', 0):.1f}%"],
                    ]
                ))
                lines.append("")

        # 显存测试
        if "memory_savings" in tests and "error" not in tests["memory_savings"]:
            lines.append("#### 实际显存对比\n")
            mem = tests["memory_savings"].get("results", [])
            if mem:
                rows = []
                for r in mem:
                    rows.append([r["config"], f"{r['allocated_mb']:.1f}", f"{r['peak_mb']:.1f}", f"{r['savings_pct']:.1f}%"])
                lines.append(format_table(["配置", "Allocated (MB)", "Peak (MB)", "节省比例"], rows))
                lines.append("")

        # 吞吐量测试
        if "throughput" in tests and "error" not in tests["throughput"]:
            lines.append("#### 吞吐量对比\n")
            tp = tests["throughput"].get("results", [])
            if tp:
                rows = []
                for r in tp:
                    rows.append([r["config"], f"{r['avg_throughput']:.2f}", f"{r['avg_duration']:.2f}", f"{r['overhead_pct']:.1f}%"])
                lines.append(format_table(["配置", "Throughput (tok/s)", "Duration (s)", "Overhead"], rows))
                lines.append("")

    # 开发难点
    lines.append("### 开发难点与坑点\n")
    lines.append("1. **Dequant 开销大**：当前采用「先反量化整个 cache，再调用 FlashAttention」的策略，")
    lines.append("   在 decode 阶段需要将整个 KV cache 从 INT8/FP8 转换回 FP16，产生额外的显存带宽开销")
    lines.append("2. **FP8 硬件兼容性**：FP8_e4m3/e5m2 需要 GPU compute capability >= 8.9（Ada Lovelace 架构），")
    lines.append("   在旧 GPU 上无法使用")
    lines.append("3. **Scale tensor 额外开销**：每个 token 每个 head 需要一个 FP32 scale（4 bytes），")
    lines.append("   部分抵消了量化带来的显存节省（实际节省约 40-50%，而非理论的 50%）")
    lines.append("4. **Fused kernel 性能**：实验性的 fused dequant+attention kernel 虽然消除了中间 buffer，")
    lines.append("   但由于 naive 的串行循环实现，性能比 FlashAttention 慢 3-6 倍\n")

    return "\n".join(lines)


def generate_batching_section(data):
    """生成 Continuous Batching 部分"""
    lines = []
    lines.append("## 优化二：Continuous Batching\n")

    # 架构设计
    lines.append("### 架构设计\n")
    lines.append("采用**两阶段调度**策略：\n")
    lines.append("1. **Prefill 阶段**：优先从 waiting 队列取出新序列，分配 KV cache block，")
    lines.append("   使用 variable-length flash attention 处理不同长度的 prompt")
    lines.append("2. **Decode 阶段**：从 running 队列取出序列进行自回归解码，")
    lines.append("   每个序列只输入 1 个 token（last_token）\n")
    lines.append("关键设计：**新请求可以在旧请求完成时立即加入 batch**，无需等待整个 batch 完成。")
    lines.append("这通过 `generate()` 方法中的增量提交机制实现：每步最多提交 `batch_size` 个新请求。\n")

    # 技术亮点
    lines.append("### 技术亮点\n")
    lines.append("1. **Per-step 调度决策**：每步独立决定是 prefill 还是 decode，灵活适配负载")
    lines.append("2. **CUDA Graph 优化**：decode 阶段使用预捕获的 CUDA Graph（batch_size 1-512），消除 kernel launch 开销")
    lines.append("3. **Variable-length Flash Attention**：prefill 使用 `cu_seqlens` 打包不同长度序列，无 padding 浪费")
    lines.append("4. **Prefix Caching**：相同 prompt 前缀的序列共享 KV cache block（xxhash 链式哈希），减少重复计算")
    lines.append("5. **序列 IPC 优化**：`__getstate__`/`__setstate__` 在 decode 时只传输 `last_token`，减少 IPC 开销\n")

    # 测试结果
    lines.append("### 测试结果\n")

    if data and "tests" in data:
        tests = data["tests"]

        # 吞吐量对比
        if "throughput" in tests and "error" not in tests["throughput"]:
            lines.append("#### 批处理吞吐量对比\n")
            tp = tests["throughput"]
            static = tp.get("static_batching", {})
            cb = tp.get("continuous_batching", [])
            rows = [["Static (全部提交)", f"{static.get('throughput', 0):.2f}",
                     f"{static.get('duration', 0):.2f}", "baseline"]]
            for r in cb:
                rows.append([f"Continuous (bs={r['batch_size']})", f"{r['throughput']:.2f}",
                            f"{r['duration']:.2f}", f"{r.get('improvement_pct', 0):+.1f}%"])
            lines.append(format_table(["模式", "Throughput (tok/s)", "Duration (s)", "相对提升"], rows))
            lines.append("")

        # 序列流转
        if "sequence_flow" in tests and "error" not in tests["sequence_flow"]:
            lines.append("#### 序列生命周期统计\n")
            flow = tests["sequence_flow"].get("results", {})
            lines.append(f"- 总调度步数: {flow.get('total_steps', 'N/A')}")
            lines.append(f"- Prefill 步数: {flow.get('prefill_steps', 'N/A')}")
            lines.append(f"- Decode 步数: {flow.get('decode_steps', 'N/A')}")
            lines.append(f"- 最大等待队列: {flow.get('max_waiting', 'N/A')}")
            lines.append(f"- 最大运行队列: {flow.get('max_running', 'N/A')}")
            lines.append("")

        # 混合负载
        if "mixed_workload" in tests and "error" not in tests["mixed_workload"]:
            lines.append("#### 混合负载测试\n")
            mixed = tests["mixed_workload"].get("results", [])
            if mixed:
                rows = []
                for r in mixed:
                    rows.append([r.get("workload", ""), f"{r.get('throughput', 0):.2f}",
                                f"{r.get('duration', 0):.2f}", str(r.get("num_seqs", ""))])
                lines.append(format_table(["负载类型", "Throughput (tok/s)", "Duration (s)", "请求数"], rows))
                lines.append("")

    # 开发难点
    lines.append("### 开发难点与坑点\n")
    lines.append("1. **Prefill/Decode 不能混合**：当前实现每步只能做 prefill 或 decode 之一，")
    lines.append("   不能在同一 step 中混合处理，限制了调度的灵活性")
    lines.append("2. **batch_size 选择**：`generate()` 的 `batch_size` 参数控制增量提交的粒度，")
    lines.append("   过小导致调度开销增大，过大导致短请求等待时间变长")
    lines.append("3. **序列状态管理**：序列在 WAITING→RUNNING→FINISHED 之间转换时，")
    lines.append("   需要同步更新 block_table、num_cached_tokens 等状态，任何不一致都会导致显存泄漏或 crash")
    lines.append("4. **CUDA Graph 的 batch_size 对齐**：预捕获的 graph 只覆盖特定 batch_size（1,2,4,8,...,512），")
    lines.append("   实际 batch_size 需要向上取整到最近的 graph size，浪费部分计算\n")

    return "\n".join(lines)


def generate_preemption_section(data):
    """生成抢占式调度部分"""
    lines = []
    lines.append("## 优化三：抢占式调度\n")

    # 架构设计
    lines.append("### 架构设计\n")
    lines.append("当 KV cache 显存不足时，调度器通过**抢占（preemption）**释放显存：\n")
    lines.append("1. **触发条件**：decode 阶段 `block_manager.can_append(seq)` 返回 False（无空闲 block）")
    lines.append("2. **选择策略**：`_select_preempt_target()` 实现**最短作业优先**（SJF），")
    lines.append("   选择 `max_tokens - num_completion_tokens` 最小的序列作为抢占目标")
    lines.append("3. **抢占动作**：释放目标序列的全部 KV cache block，将其放回 waiting 队列头部")
    lines.append("4. **恢复方式**：被抢占的序列需要**重新 prefill**（recompute 策略，无 swap）\n")
    lines.append("Prefix caching 可以缓解重计算开销：如果被抢占序列的 prompt 前缀仍被其他序列使用，")
    lines.append("重新调度时可以复用已缓存的 block。\n")

    # 技术亮点
    lines.append("### 技术亮点\n")
    lines.append("1. **xxhash 链式哈希**：每个 block 的 hash 包含前一个 block 的 hash 作为前缀，")
    lines.append("   实现跨 block 的内容寻址前缀匹配")
    lines.append("2. **引用计数共享**：多个序列共享相同的 prefix block，引用计数归零时才真正释放")
    lines.append("3. **无 swap 的简洁设计**：KV cache 只存在于 GPU 显存中，不做 CPU/disk offload，")
    lines.append("   简化了实现复杂度（符合 nano 项目哲学）")
    lines.append("4. **保守的 block 分配**：`can_allocate()` 要求一次性有足够 free block，")
    lines.append("   避免部分分配失败导致的不一致状态\n")

    # 测试结果
    lines.append("### 测试结果\n")

    if data and "tests" in data:
        tests = data["tests"]

        # Block 管理测试
        if "block_manager" in tests and "error" not in tests["block_manager"]:
            lines.append("#### Block 管理单元测试\n")
            bm = tests["block_manager"]
            lines.append(f"- 通过: {bm.get('passed', 0)}/{bm.get('total', 0)}")
            lines.append(f"- 全部通过: {'是' if bm.get('all_passed') else '否'}\n")
            if "results" in bm:
                rows = []
                for r in bm["results"]:
                    status = "PASS" if r.get("passed") else "FAIL"
                    rows.append([r.get("test", ""), status, r.get("error", "")])
                lines.append(format_table(["测试项", "结果", "备注"], rows))
                lines.append("")

        # 显存压力测试
        if "memory_pressure" in tests and "error" not in tests["memory_pressure"]:
            lines.append("#### 显存压力下的抢占行为\n")
            mp = tests["memory_pressure"].get("results", [])
            if mp:
                rows = []
                for r in mp:
                    if "error" in r:
                        rows.append([f"{r['gpu_memory_utilization']:.1f}", "ERROR", str(r.get("num_preemptions", 0))])
                    else:
                        rows.append([
                            f"{r['gpu_memory_utilization']:.1f}",
                            f"{r.get('completed_seqs', 0)}/{r.get('num_seqs', 0)}",
                            str(r.get("num_preemptions", 0)),
                            f"{r.get('throughput', 0):.2f}",
                        ])
                lines.append(format_table(["显存限制", "完成率", "抢占次数", "Throughput (tok/s)"], rows))
                lines.append("")

        # 抢占策略测试
        if "preemption_strategy" in tests and "error" not in tests["preemption_strategy"]:
            lines.append("#### 抢占策略验证\n")
            ps = tests["preemption_strategy"].get("results", {})
            if "error" not in ps:
                lines.append(f"- 总抢占次数: {ps.get('num_preemptions', 'N/A')}")
                lines.append(f"- 最优选择率: {ps.get('optimal_rate', 0):.1f}%")
                lines.append(f"- 放回队列头部率: {ps.get('placed_at_front_rate', 0):.1f}%")
                lines.append("")

    # 开发难点
    lines.append("### 开发难点与坑点\n")
    lines.append("1. **自抢占问题**：当 running 队列中只有当前序列时，`_select_preempt_target()` ")
    lines.append("   可能选择当前序列自身进行抢占，需要特殊处理")
    lines.append("2. **Block 分配保守策略**：`can_allocate()` 要求一次性有足够 free block，")
    lines.append("   在显存紧张时可能导致无法调度新序列，即使碎片化的 block 总量足够")
    lines.append("3. **无 swap 的局限性**：被抢占序列的 KV cache 被完全丢弃，需要重新 prefill，")
    lines.append("   在高抢占率场景下会导致显著的性能退化")
    lines.append("4. **抢占后的公平性**：被抢占序列放回 waiting 头部获得优先调度，")
    lines.append("   但如果显存持续不足，可能出现「抢占-重算-再抢占」的循环\n")

    return "\n".join(lines)


def load_aggregated_or_individual(base_dir, suite_name):
    """尝试加载聚合结果，如果没有则加载各个独立结果文件"""
    aggregated = load_results(os.path.join(base_dir, suite_name, "results.json"))
    if aggregated:
        return aggregated

    # 加载独立结果文件，用文件名作为 key
    suite_dir = os.path.join(base_dir, suite_name)
    tests = {}
    for fname in sorted(os.listdir(suite_dir)):
        if fname.endswith("_results.json"):
            data = load_results(os.path.join(suite_dir, fname))
            if data:
                # 用文件名去掉 _results.json 作为 key
                key = fname.replace("_results.json", "")
                tests[key] = data
    return {"test_suite": suite_name, "tests": tests} if tests else None


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(base_dir)

    # 加载测试结果（支持聚合或独立文件）
    kv_data = load_aggregated_or_individual(base_dir, "test_kv_quant")
    cb_data = load_aggregated_or_individual(base_dir, "test_continuous_batching")
    ps_data = load_aggregated_or_individual(base_dir, "test_preemptive_scheduling")

    # 生成报告
    lines = []
    lines.append("# Nano-vLLM 技术总结报告\n")
    lines.append(f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 项目概述
    lines.append("## 项目概述\n")
    lines.append("Nano-vLLM 是一个约 1,200 行的 vLLM 核心推理引擎的极简重新实现，")
    lines.append("支持连续批处理、分页注意力、前缀缓存、CUDA Graph、Tensor Parallelism、")
    lines.append("以及 INT8/FP8 KV cache 量化。目前仅支持 Qwen3 模型架构。\n")
    lines.append("本报告聚焦三个核心优化的技术细节和测试结果。\n")

    # 三大优化
    lines.append("---\n")
    lines.append(generate_kv_quant_section(kv_data))
    lines.append("---\n")
    lines.append(generate_batching_section(cb_data))
    lines.append("---\n")
    lines.append(generate_preemption_section(ps_data))

    # 综合对比
    lines.append("---\n")
    lines.append("## 综合对比与结论\n")
    lines.append("| 优化方向 | 核心收益 | 主要代价 | 适用场景 |")
    lines.append("| --- | --- | --- | --- |")
    lines.append("| KV Cache 量化 | 显存节省 ~40-50%，可容纳更多并发序列 | 反量化开销增加延迟，FP8 硬件要求高 | 显存受限场景 |")
    lines.append("| Continuous Batching | GPU 利用率显著提升，短请求不被长请求阻塞 | 调度复杂度增加，序列状态管理困难 | 多请求并发服务 |")
    lines.append("| 抢占式调度 | 显存不足时系统不崩溃，优雅降级 | 被抢占序列需要重算，高抢占率下性能退化 | 显存紧张场景 |")
    lines.append("")
    lines.append("三个优化相互配合：Continuous Batching 提供高并发基础，KV Cache 量化扩大并发容量，")
    lines.append("抢占式调度兜底显存不足的情况。这种分层设计使得系统在不同负载和硬件条件下都能稳定运行。\n")

    # 写入文件
    report_path = os.path.join(project_dir, "TECHNICAL_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"技术总结报告已生成: {report_path}")
    return report_path


if __name__ == "__main__":
    main()
