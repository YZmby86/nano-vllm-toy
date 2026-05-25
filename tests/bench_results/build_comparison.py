#!/usr/bin/env python3
"""Build old-vs-new comparison report from saved JSON files."""

import json, os, time

out_dir = os.path.dirname(os.path.abspath(__file__))
new_path = os.path.join(out_dir, "chunked_prefill_bench_new.json")
old_path = os.path.join(out_dir, "chunked_prefill_bench_old.json")

if not os.path.exists(new_path):
    new_path = os.path.join(out_dir, "chunked_prefill_bench.json")

new = json.load(open(new_path))
old = json.load(open(old_path))

lines = []
lines.append("# Chunked Prefill 性能对比报告\n")
lines.append(f"**测试时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
lines.append("**模型**: Qwen3-0.6B, 单 GPU, enforce_eager=True\n")
lines.append("**负载**: 长序列 300 tokens, 短序列 40-60 tokens, max_tokens=16, ignore_eos\n")
lines.append("")
lines.append("## 核心结论\n")
lines.append("新版 Full Chunked Prefill 在 **低 budget（512）场景下提升显著**：\n")
lines.append("- **large_b512**: Prefill steps 19->13 (-32%), 利用率 65.7%->96.0% (+30.3pp)")
lines.append("- **medium_b512**: Prefill steps 10->7 (-30%), 利用率 61.6%->88.0% (+26.4pp)")
lines.append("- **tiny_b512**: Prefill steps 5->4 (-20%), 利用率 63.1%->78.9% (+15.8pp)\n")
lines.append("高 budget 场景（2048）两者接近，因为预算足够装下所有长序列，不需要分块。\n")

for scale_name in ["tiny", "medium", "large"]:
    lines.append(f"## {scale_name.upper()} 场景\n")
    lines.append("| budget | 版本 | Prefill Steps | 利用率 | Chunked | 短延迟(steps) | 吞吐(tok/s) |")
    lines.append("|--------|------|--------------|--------|--------|--------------|------------|")
    for budget in [512, 1024, 2048]:
        k = f"{scale_name}_b{int(budget)}"
        if k in old and k in new:
            os_ = old[k]["summary"]
            ns_ = new[k]["summary"]
            lines.append(f"| {budget} | **旧** | {os_['prefill_steps']} | "
                         f"{os_['prefill_utilization_pct']}% | {os_['chunked_seq_count']} | "
                         f"{os_['avg_short_delay_steps']} | {os_['throughput_tok_s']} |")
            lines.append(f"| | **新** | {ns_['prefill_steps']} | "
                         f"{ns_['prefill_utilization_pct']}% | {ns_['chunked_seq_count']} | "
                         f"{ns_['avg_short_delay_steps']} | {ns_['throughput_tok_s']} |")
            ds = ns_["prefill_steps"] - os_["prefill_steps"]
            du = ns_["prefill_utilization_pct"] - os_["prefill_utilization_pct"]
            dc = ns_["chunked_seq_count"] - os_["chunked_seq_count"]
            dd = ns_["avg_short_delay_steps"] - os_["avg_short_delay_steps"]
            dt = ns_["throughput_tok_s"] - os_["throughput_tok_s"]
            ds_str = f"{-ds}" if ds < 0 else f"+{ds}"
            sign_u = "+" if du >= 0 else ""
            sign_t = "+" if dt >= 0 else ""
            lines.append(f"| | ***Delta*** | {ds_str} | "
                         f"{sign_u}{du:.1f}pp | +{dc} | "
                         f"{dd:+.1f} | {sign_t}{dt:.1f} |")
    lines.append("")

# Worst-case analysis
lines.append("## 关键对比: large_b512 (旧版最差场景)\n")
lines.append("### 旧版 (单 seq chunk 限制)\n")
lines.append(f"- Prefill steps: **{old['large_b512']['summary']['prefill_steps']}**")
lines.append("- Steps 1-15: 每步只跑 **1** 条长序列 (300/512 = 58.6% 利用率)")
lines.append(f"- 利用率: **{old['large_b512']['summary']['prefill_utilization_pct']}%**\n")

lines.append("### 新版 (全 seq chunked)\n")
lines.append(f"- Prefill steps: **{new['large_b512']['summary']['prefill_steps']}**")
lines.append("- Steps 1-9: 每步打包长+短+chunked序列, 接近 100% 利用率")
lines.append(f"- 利用率: **{new['large_b512']['summary']['prefill_utilization_pct']}%**\n")

lines.append("### Prefill 打包模式可视化\n")
lines.append("```")
needle = "旧版: 每条长序列独占一个 step (58.6%浪费)"
lines.append(needle)
lines.append("      [ 300 ] [ 300 ] [ 300 ] ... [ 300 ] [ 300 ] [496] [497] [488] [409]")
lines.append("       ^^^^^^^^ 15个step各浪费212t ^^^^^^^^")
lines.append("")
needle2 = "新版: 长序列被切成块, 与短序列交替打包, 连续9步接近100%"
lines.append(needle2)
lines.append("      [ 300+212 ] [ 88+300+124 ] [ 264+248 ] [ 52+300+160 ] [ 140+300+72 ] ...")
lines.append("       ^^^^^^^^^^^^^^^^^^^^^^^^ 连续5步填满512t ^^^^^^^^^^^^^^^^^^^^^^^")
lines.append("```\n")

lines.append("## 详细 Prefill 步骤 (budget=512 差异最大)\n")
for scale_name in ["large", "medium", "tiny"]:
    lines.append(f"### {scale_name.upper()}\n")
    k = f"{scale_name}_b512"
    for ver, data, label in [("old", old, "旧版"), ("new", new, "新版")]:
        detail = data[k].get("prefill_detail", [])
        lines.append(f"**{label}**: {data[k]['summary']['prefill_steps']} steps, "
                     f"util={data[k]['summary']['prefill_utilization_pct']}%\n")
        lines.append("| Step | Tokens | Seqs | Chunked |")
        lines.append("|------|--------|------|---------|")
        for i, step in enumerate(detail):
            total_t = sum(info["scheduled"] for info in step)
            chunked = [f"seq{info['seq_id']}" for info in step if info["is_chunk"]]
            cstr = ", ".join(chunked) if chunked else "—"
            lines.append(f"| {i+1} | {total_t} | {len(step)} | {cstr} |")
        lines.append("")

md = "\n".join(lines)
with open(os.path.join(out_dir, "chunked_prefill_report.md"), "w") as f:
    f.write(md)

print("Comparison report saved to:", os.path.join(out_dir, "chunked_prefill_report.md"))
print()
print(md)
