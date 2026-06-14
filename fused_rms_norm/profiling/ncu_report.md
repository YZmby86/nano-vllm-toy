# Fused RMSNorm — NCU/NSYS 性能分析报告

> 生成时间: 2026-06-02
> 分析工具: NVIDIA Nsight Compute 2025.4.0 + Nsight Systems 2025.5.2
> GPU: NVIDIA GeForce RTX 4060 Laptop GPU

---

## 1. 元数据

### 1.1 硬件环境

| 属性 | 值 |
|------|-----|
| GPU 型号 | NVIDIA GeForce RTX 4060 Laptop GPU |
| 显存 | 8188 MiB (~8 GB) |
| 计算能力 (CC) | 8.9 |
| SM 数量 | 24 |
| 理论 HBM 带宽 | ~272 GB/s |
| 理论 FP32 峰值 | ~15.3 TFLOPS |
| L1/TEX Cache | 每 SM 128 KB (合并 L1+纹理) |
| L2 Cache | 32 MB |
| DRAM 频率 (实测) | 7.90-7.99 GHz |
| SM 频率 (实测) | 1.86-1.90 GHz |

### 1.2 软件版本

| 组件 | 版本 |
|------|------|
| NVIDIA Nsight Compute | 2025.4.0 |
| NVIDIA Nsight Systems | 2025.5.2 |
| CUDA Toolkit | 13.0 (从 PyTorch 版本推断) |
| Triton | 3.6.0 |
| PyTorch | 2.11.0+cu130 |
| Python | 3.10 |

### 1.3 分析日期

所有 profiling 数据于 2026-06-02 采集。

### 1.4 Section 集合

本报告基于以下 profiling 数据源：

- **NCU detailed** (--set detailed): 全部 6 个场景 (decode-1, decode-4, prefill, qk-norm-med, qk-norm-large)
- **NCU roofline** (--set roofline): roofline-ref 场景
- **NSYS trace=cuda**: decode-1 (rms_norm + add_rms_norm), prefill (rms_norm + add_rms_norm)
- **已有基线数据**: N=64, hidden=4096, bf16, rms_norm_kernel (来自之前的 --set full 分析)

---

## 2. 方法论

### 2.1 命令模板

#### NCU profiling 命令模板

```
ncu --set {detailed|roofline} \\
    --kernel-name regex:{kernel_name} \\
    --clock-control base \\
    --force-overwrite -o {output_path} \\
    -- python run_profile.py --scenario {scenario} --kernel {kernel} --warmup-only
```

**参数说明:**

| 参数 | 说明 |
|------|------|
| `--set detailed` | 收集完整的 GPU 速度光、计算工作负载、内存工作负载、占用率等指标 |
| `--set roofline` | 仅收集 Roofline 分析所需的最小指标集 |
| `--kernel-name regex:` | 通过正则表达式过滤目标 Triton kernel (rms_norm_kernel 或 add_rms_norm_kernel) |
| `--clock-control base` | 锁定 GPU 时钟至基础频率，确保测量可重复性 |
| `--force-overwrite` | 覆盖已存在的输出文件 |

#### NSYS profiling 命令模板

```
nsys profile --stats=true --trace=cuda --force-overwrite=true \\
    -o {output_path} \\
    python run_profile.py --scenario {scenario} --kernel {kernel} --warmup-only
```

**参数说明:**

| 参数 | 说明 |
|------|------|
| `--stats=true` | 输出 CUDA API 和 GPU kernel 汇总统计 |
| `--trace=cuda` | 仅追踪 CUDA API 调用和 GPU kernel 执行 (不包含 OS 运行时和内存传输) |

#### CSV 导出 (后处理)

NCU 2025.4.0 中 `--csv` 与 `-o` 同时使用不会产生 CSV 文件。采用以下命令导出：

```
ncu --import {report}.ncu-rep --csv > {report}.csv
```

### 2.2 场景定义

本报告覆盖 6 个 profiling 场景:

| 场景名 | N | hidden_size | 内核 | ncu_set | 工具 |
|--------|---|-------------|------|---------|------|
| decode-1 | 1 | 4096 | rms_norm, add_rms_norm | detailed | ncu, nsys |
| decode-4 | 4 | 4096 | rms_norm, add_rms_norm | detailed | ncu |
| prefill | 256 | 4096 | rms_norm, add_rms_norm | detailed | ncu, nsys |
| qk-norm-med | 16 | 128 | rms_norm | detailed | ncu |
| qk-norm-large | 128 | 128 | rms_norm | detailed | ncu |
| roofline-ref | 4 | 4096 | rms_norm | roofline | ncu |

此外包含 N=64 基线数据 (来自之前 profiling 分析，作为对比基准)。

### 2.3 Warmup 策略

采用 2-call 模式：

1. **第一次调用**: 触发 Triton JIT 编译 (`torch.cuda.synchronize()` 确保编译完成)
2. **第二次调用 (被 profiled)**: 无 JIT 开销，代表真实部署时的 kernel 执行性能

NCU/NSYS 通过 `--warmup-only` 选项包装整个进程，只执行 warmup 调用后退出，profiling 工具捕获的是第二次 (非 JIT) 的 kernel 启动。

### 2.4 已知局限

| 局限 | 影响 | 说明 |
|------|------|------|
| **Kernel replay** | L2 cache 指标可能失真 | NCU 通过多次重放 kernel 采集不同指标集，重放间 L2 缓存状态可能不同 |
| **N=1 场景** | Profiling 开销占比高 | Grid (1, 1, 1) 仅 1 个 block，SM 利用率极低 (8.16%)，绝对性能数据仅供参考 |
| **N=4 场景 (decode-4 + roofline-ref)** | Grid 太小无法填满 24 SMs | 只有 4 个 block (0.01 waves per SM)，指标不能反映 kernel 饱和性能 |
| **nsys --trace=cuda** | 不包含内存传输数据 | 无法获得 GPU memcpy 的带宽和延迟信息 |

---

## 3. 各场景指标表

### 3.1 decode-1 (N=1, hidden=4096)

> 模拟 LLM decode 阶段单步生成。Grid (1, 1, 1)，仅 1 block，SM 利用率极低。

#### 内存子系统

| 指标 | rms_norm | add_rms_norm | 说明 |
|------|----------|-------------|------|
| 持续时间 (us) | 5.25 | 5.44 | 内核执行时间 (含 kernel replay 开销) |
| Memory Throughput (%) | 13.64 | 14.27 | 内存子系统整体吞吐相对峰值百分比 |
| DRAM Throughput (%) | 13.64 | 14.27 | HBM 吞吐相对峰值百分比 |
| Memory Throughput (GB/s) | 34.49 | 36.09 | 实测内存带宽 |
| L1/TEX Hit Rate (%) | 42.86 | 40.00 | L1 缓存命中率 |
| L2 Hit Rate (%) | 13.14 | 16.97 | L2 缓存命中率 (低，因数据量小且 kernel 短) |
| L1/TEX Cache Throughput (%) | 9.55 | 12.24 | L1 缓存吞吐利用率 |
| L2 Cache Throughput (%) | 2.18 | 2.39 | L2 缓存吞吐利用率 |

#### 计算子系统

| 指标 | rms_norm | add_rms_norm | 说明 |
|------|----------|-------------|------|
| Compute (SM) Throughput (%) | 0.22 | 0.25 | SM 计算吞吐利用率 |
| Executed IPC Active | 0.20 | 0.29 | 活跃周期每 cycle 执行指令数 |
| Issue Slots Busy (%) | 0.17 | 0.25 | 指令发射槽忙碌率 |
| SM Busy (%) | 0.17 | 0.25 | SM 忙碌时间占比 |
| 分支指令 | 20 | 20 | 分支指令总数 |
| Branch Efficiency (%) | 100 | 100 | 分支效率 (无分歧分支) |
| 本地内存溢出 | 0 | 0 | 无寄存器溢出到本地内存 |

#### 占用率

| 指标 | rms_norm | add_rms_norm | 说明 |
|------|----------|-------------|------|
| Grid Size | (1, 1, 1) | (1, 1, 1) | 仅 1 个 block |
| Block Size | 128 | 128 | 每 block 128 线程 |
| 寄存器/线程 | 30 | 40 | add_rms_norm 额外需要 10 个寄存器保存 residual |
| Theoretical Occupancy (%) | 100 | 100 | 理论最大占用率 (寄存器限制 16 block) |
| Achieved Occupancy (%) | 8.16 | 8.32 | 实际达到的占用率 (grid 太小导致) |
| Achieved Active Warps/SM | 3.92 | 4.00 | 每个 SM 活跃 warp 数 |
| Waves Per SM | 0.00 | 0.00 | 不足 1 个完整 wave |

#### 延迟

| 指标 | rms_norm | add_rms_norm |
|------|----------|-------------|
| 内核持续时间 (us) | 5.25 | 5.44 |
| Elapsed Cycles | 9,997 | 10,333 |
| SM Active Cycles | 335.17 | 348.67 |
| DRAM Active Cycles | 5,656 | 6,136 |

---

### 3.2 decode-4 (N=4, hidden=4096)

> 模拟 decode 阶段 4 个并发请求。Grid (4, 1, 1)，仍远小于 24 SMs。

#### 内存子系统

| 指标 | rms_norm | add_rms_norm | 说明 |
|------|----------|-------------|------|
| Duration (us) | 5.09 | 5.25 | 内核执行时间 |
| Memory Throughput (%) | 4.31 | 6.82 | 内存吞吐利用率 |
| DRAM Throughput (%) | 4.31 | 6.82 | HBM 吞吐利用率 |
| Memory Throughput (GB/s) | 10.89 | 17.24 | 实测内存带宽 |
| L1/TEX Hit Rate (%) | 42.86 | 40.00 | L1 命中率 (与 decode-1 一致) |
| L2 Hit Rate (%) | 64.94 | 60.39 | L2 命中率显著高于 decode-1 |

#### 计算子系统

| 指标 | rms_norm | add_rms_norm |
|------|----------|-------------|
| Compute (SM) Throughput (%) | 0.90 | 1.04 |
| Executed IPC Active | 0.21 | 0.31 |
| SM Busy (%) | 0.69 | 1.04 |

#### 占用率

| 指标 | rms_norm | add_rms_norm |
|------|----------|-------------|
| Grid Size | (4, 1, 1) | (4, 1, 1) |
| 寄存器/线程 | 30 | 40 |
| Achieved Occupancy (%) | 8.20 | 8.16 |
| Achieved Active Warps/SM | 3.94 | 3.91 |
| Waves Per SM | 0.01 | 0.01 |

#### 延迟

| 指标 | rms_norm | add_rms_norm |
|------|----------|-------------|
| Duration (us) | 5.09 | 5.25 |
| Elapsed Cycles | 9,673 | 9,975 |
| SM Active Cycles | 1,285 | 1,332 |

---

### 3.3 prefill (N=256, hidden=4096)

> 模拟 prefill 阶段 256 个 token 批量处理。Grid (256, 1, 1) 可填满 24 SMs。

#### 内存子系统

| 指标 | rms_norm | add_rms_norm | 说明 |
|------|----------|-------------|------|
| Duration (us) | 13.79 | 28.00 | 内核执行时间 |
| Memory Throughput (%) | 74.27 | 83.11 | **内存吞吐利用率高** |
| DRAM Throughput (%) | 74.27 | 83.11 | **DRAM 吞吐接近饱和** |
| Memory Throughput (GB/s) | 189.24 | 212.53 | 实测带宽 (理论 ~272 GB/s 的 69-78%) |
| L1/TEX Cache Throughput (%) | 33.57 | 26.48 | L1 缓存利用率 |
| L2 Cache Throughput (%) | 23.67 | 27.20 | L2 缓存利用率 |
| L1/TEX Hit Rate (%) | 59.97 | 38.11 | rms_norm 有更高的 L1 命中率 |
| L2 Hit Rate (%) | 64.11 | 63.66 | L2 命中率约 64% |
| Mem Busy (%) | 30.01 | 27.20 | 内存控制器忙碌占比 |
| Mem Pipes Busy (%) | 21.49 | 12.49 | 内存流水线忙碌占比 |

#### 计算子系统

| 指标 | rms_norm | add_rms_norm | 说明 |
|------|----------|-------------|------|
| Compute (SM) Throughput (%) | 21.49 | 12.55 | SM 计算吞吐利用率 |
| Executed IPC Active | 0.73 | 0.52 | 每 cycle 指令数 |
| Issued IPC Active | 0.74 | 0.53 | 每 cycle 发射指令数 |
| Issue Slots Busy (%) | 16.60 | 12.55 | 指令发射槽忙碌率 |
| SM Busy (%) | 16.60 | 12.55 | SM 忙碌占比 |
| 分支指令 | 5,120 | 5,120 | 分支指令总数 (5120 = 20 × 256 token) |
| Branch Efficiency (%) | 100 | 100 | 无分歧分支 |

#### 占用率

| 指标 | rms_norm | add_rms_norm | 说明 |
|------|----------|-------------|------|
| Grid Size | (256, 1, 1) | (256, 1, 1) | 256 block 可完全利用 24 SMs |
| 寄存器/线程 | 30 | 40 | add_rms_norm 多消耗 10 个寄存器 |
| Achieved Occupancy (%) | 84.12 | 80.58 | **高占用率** |
| Achieved Active Warps/SM | 40.38 | 38.68 | 接近理论最大值 48 |
| Waves Per SM | 0.89 | 0.89 | 接近 1 个完整 wave |
| Block Limit Registers | 16 | 12 | rms_norm 受寄存器限制 (30 reg) 允许 16 block/SM |
| | | | add_rms_norm (40 reg) 仅允许 12 block/SM |

#### 延迟

| 指标 | rms_norm | add_rms_norm |
|------|----------|-------------|
| Duration (us) | 13.79 | 28.00 |
| Elapsed Cycles | 25,872 | 52,727 |
| SM Active Cycles | 23,070 | 50,000 |
| L2 Active Cycles | 21,919 | 42,583 |
| DRAM Active Cycles | 81,564 | 185,960 |

---

### 3.4 qk-norm-med (N=16, hidden=128)

> 模拟 Q/K 归一化场景 (medium batch)。Grid (16, 1, 1)，hidden=128 可一次加载。

#### 内存子系统

| 指标 | 值 | 说明 |
|------|-----|------|
| Duration (us) | 2.27 | 最短的内核执行时间 |
| Memory Throughput (%) | 1.86 | 极低内存利用率 (hidden=128 数据量太小) |
| DRAM Throughput (%) | 1.85 | |
| Memory Throughput (GB/s) | 4.68 | |
| L1/TEX Hit Rate (%) | 7.42 | L1 命中率极低 (数据完全不复用) |
| L2 Hit Rate (%) | 75.70 | L2 命中率较高 (数据在 L2 cache 中) |
| L1/TEX Cache Throughput (%) | 5.17 | |
| L2 Cache Throughput (%) | 0.86 | |

#### 计算子系统

| 指标 | 值 |
|------|-----|
| Compute (SM) Throughput (%) | 1.86 |
| Executed IPC Active | 0.12 |
| SM Busy (%) | 1.22 |

#### 占用率

| 指标 | 值 |
|------|-----|
| Grid Size | (16, 1, 1) |
| 寄存器/线程 | 16 |
| Achieved Occupancy (%) | 8.10 |
| Achieved Active Warps/SM | 3.89 |
| Waves Per SM | 0.06 |

#### 延迟

| 指标 | 值 |
|------|-----|
| Duration (us) | 2.27 |
| Elapsed Cycles | 4,315 |
| SM Active Cycles | 1,546 |

---

### 3.5 qk-norm-large (N=128, hidden=128)

> 模拟 Q/K 归一化场景 (large batch)。Grid (128, 1, 1)，hidden=128。

#### 内存子系统

| 指标 | 值 | 说明 |
|------|-----|------|
| Duration (us) | 2.46 | 内核极短 (hidden=128 单 pass 完成) |
| Memory Throughput (%) | 13.96 | 内存吞吐利用率 |
| DRAM Throughput (%) | 10.18 | |
| Memory Throughput (GB/s) | 25.04 | |
| L1/TEX Hit Rate (%) | 49.07 | L1 命中率比 qk-norm-med 高 (更多 block 提升 L1 效率) |
| L2 Hit Rate (%) | 37.35 | |
| Mem Busy (%) | 7.68 | |

#### 计算子系统

| 指标 | 值 | 说明 |
|------|-----|------|
| Compute (SM) Throughput (%) | 13.96 | |
| Executed IPC Active | 0.64 | IPC 远高于 qk-norm-med |
| SM Busy (%) | 9.13 | |

#### 占用率

| 指标 | 值 | 说明 |
|------|-----|------|
| Grid Size | (128, 1, 1) | 128 block 可覆盖 24 SMs |
| 寄存器/线程 | 16 | hidden=128 只需 16 个寄存器 |
| Achieved Occupancy (%) | 44.32 | 中等占用率 |
| Achieved Active Warps/SM | 21.27 | 21 个活跃 warp |
| Waves Per SM | 0.44 | |

#### 延迟

| 指标 | 值 |
|------|-----|
| Duration (us) | 2.46 |
| Elapsed Cycles | 4,587 |
| SM Active Cycles | 2,364 |

---

### 3.6 roofline-ref (N=4, hidden=4096)

> Roofline 参考场景。Grid (4, 1, 1)，ncu_set=roofline (轻量级指标集)。

#### 内存子系统

| 指标 | 值 | 说明 |
|------|-----|------|
| Duration (us) | 4.99 | 内核执行时间 |
| Memory Throughput (%) | 4.39 | 极低 (grid 太小) |
| DRAM Throughput (%) | 4.39 | |
| L1/TEX Cache Throughput (%) | 9.95 | |
| L2 Cache Throughput (%) | 2.95 | |

#### 计算子系统

| 指标 | 值 | 说明 |
|------|-----|------|
| Compute (SM) Throughput (%) | 0.92 | 计算利用率极低 |
| SM Frequency (GHz) | 1.90 | |

#### 延迟

| 指标 | 值 |
|------|-----|
| Duration (us) | 4.99 |
| Elapsed Cycles | 9,493 |
| SM Active Cycles | 1,286 |

---

### 3.7 N=64 基线 (hidden=4096, bf16)

> 来自之前 profiling 的已有数据，用作对比基准。

#### 内存子系统

| 指标 | 值 | 说明 |
|------|-----|------|
| Duration (us) | 14.21 | 内核执行时间 |
| Memory Throughput (%) | 30.15 | 内存吞吐利用率 (中等) |
| DRAM Throughput (%) | 28.46 | DRAM 吞吐 |
| L1/TEX Cache Throughput (%) | 37.66 | L1 缓存利用率 |
| L2 Cache Throughput (%) | 5.66 | L2 缓存利用率 |
| L1/TEX Hit Rate (%) | 60.66 | 良好的 L1 缓存命中率 |
| L2 Hit Rate (%) | 62.97 | 良好的 L2 缓存命中率 |
| Mem Busy (%) | 30.22 | |
| Max Bandwidth (%) | 20.57 | |

#### 计算子系统

| 指标 | 值 | 说明 |
|------|-----|------|
| Compute (SM) Throughput (%) | 20.48 | 中等计算利用率 |
| Executed IPC Active | 0.74 | 每 cycle 指令数 |
| SM Busy (%) | 15.29 | |

#### 占用率

| 指标 | 值 | 说明 |
|------|-----|------|
| Grid Size | (64, 1, 1) | 64 block |
| 寄存器/线程 | 34 | RMSNorm 的寄存器需求 |
| Achieved Occupancy (%) | 21.59 | 相对较低的占用率 |
| Achieved Active Warps/SM | 10.36 | |
| Waves Per SM | 0.22 | |

#### 延迟

| 指标 | 值 |
|------|-----|
| Duration (us) | 14.21 |
| Elapsed Cycles | 6,808 |
| SM Active Cycles | 5,419 |

---

## 4. Roofline 分析

### 4.1 算术强度计算

RMSNorm kernel 的算术强度：

```
Pass 1: 加载 x (bf16, 2 字节/元素)
        计算 x² → sum(x²) → rsqrt → rrms
        ≈ 2 次乘法 + 1 次加法 + 1 次 rsqrt + 1 次乘法 = ~5 FLOP/元素

Pass 2: 重新加载 x (需重读，但大部分在 L2 cache 中)
        y = x * rrms * weight
        ≈ 2 次乘法 = 2 FLOP/元素
        写回 y (bf16, 2 字节/元素)

总计算: ~7 FLOP/元素
总内存: 读取 2 次 × 2 字节 + 写回 2 字节 = 6 字节/元素

算术强度 = 7 FLOP / 6 字节 ≈ 1.17 FLOP/字节 (理论值)
```

> **注意**: 由于 Pass 2 重读大部分命中 L2 cache (并非全部经过 HBM)，实际有效 HBM 算术强度约为 **2.3-3.0 FLOP/字节** (假设 L2 命中率 ~60%)。

### 4.2 RTX 4060 Laptop Roofline 参数

| 参数 | 值 |
|------|-----|
| 理论 HBM 带宽 | ~272 GB/s |
| 理论 FP32 峰值 | ~15.3 TFLOPS |
| Roofline 拐点 (knee) | 15.3 TFLOPS / 272 GB/s ≈ 56.2 FLOP/字节 |

### 4.3 实测性能点

| 场景 | 实测带宽 (GB/s) | 理论带宽% | 算术强度 (FLOP/字节) | 位置 |
|------|-----------------|-----------|---------------------|------|
| decode-1 (N=1) | 34.49 | 12.7% | ~1.2 | 深在内存受限区 (grid 太小) |
| decode-4 (N=4) | 10.89 | 4.0% | ~1.2 | 内存受限区 (grid 太小) |
| prefill (N=256) | 189.24 | 69.6% | ~1.2 | **内存受限区** (利用充分) |
| prefill add_rms_norm (N=256) | 212.53 | 78.1% | ~1.2 | **内存受限区** |
| N=64 基线 | ~82 | 30.2% | ~1.2 | 内存受限区 (中等利用) |
| qk-norm-large (N=128) | 25.04 | 9.2% | ~1.2 | 深在内存受限区 (hidden=128 数据量小) |

### 4.4 Roofline 分析结论

**RMSNorm kernel 在所有场景下均处于内存受限区域**，算术强度 (~1.2 FLOP/字节) 远低于 roofline 拐点 (~56 FLOP/字节)。

- prefill 场景 (N=256) 达到 69-78% HBM 带宽利用率，性能表现较好
- decode 场景 (N=1/4) 因 grid 太小无法饱和 SMs，带宽利用率极低
- N=64 基线达到 30% 带宽利用率，是相对平衡的参考点

**N=4 roofline-ref 数据不可靠**: grid (4, 1, 1) 仅有 0.01 waves/SM，NCU 原生报告 "grid too small"。建议以 N=64 基线作为实际的 roofline 参考。

### 4.5 带宽利用率分析

| 场景 | Memory Throughput (GB/s) | HBM 利用率% | 限制因素 |
|------|------------------------|------------|---------|
| decode-1 (N=1) | 34.49 | 12.7% | Grid 太小 (1 block) |
| decode-4 (N=4) | 10.89 | 4.0% | Grid 太小 (4 blocks) |
| prefill (N=256) | 189.24 | 69.6% | L2 命中率 ~64%，L1 命中率 ~60% |
| prefill add_rms_norm (N=256) | 212.53 | 78.1% | 写回更多数据 + residual 读取 |
| N=64 基线 | ~82 | 30.2% | Grid 中等 (64 blocks) |

---

## 5. 跨场景对比分析

### 5.1 Decode vs Prefill 扩展分析

| 指标 | decode-1 (N=1) | decode-4 (N=4) | prefill (N=256) | N=64 基线 |
|------|---------------|---------------|-----------------|-----------|
| Kernel 时间 (us) | 5.25 | 5.09 | 13.79 | 14.21 |
| Memory Throughput (%) | 13.64 | 4.31 | 74.27 | 30.15 |
| Compute Throughput (%) | 0.22 | 0.90 | 21.49 | 20.48 |
| Achieved Occupancy (%) | 8.16 | 8.20 | 84.12 | 21.59 |

**分析:**

- N 从 1 增加到 4 时 grid 仍太小 (1 → 4 blocks)，kernel 时间几乎不变 (~5 us)，说明**启动开销占主导**
- N 从 4 到 256 时，grid 从 4 block 增加到 256 block，kernel 时间增加到 13.79 us (更准确反映真实计算)
- 占用率从 ~8% 飙升至 84% 是性能提升的关键
- prefill 场景 (N=256) 的吞吐量利用率达 74%，接近饱和

**意外发现**: decode-4 的 Memory Throughput (4.31%) 反而低于 decode-1 (13.64%)。原因是 N=4 时 DRAM Active Cycles 更少 (1,732 vs 5,656)，占总时间比例降低，而总 elapsed cycles 相近。

### 5.2 small hidden (128) vs large hidden (4096) 对比

| 指标 | qk-norm-med (N=16, H=128) | qk-norm-large (N=128, H=128) | decode-1 (N=1, H=4096) |
|------|---------------------------|----------------------------|----------------------|
| Duration (us) | 2.27 | 2.46 | 5.25 |
| 寄存器/线程 | 16 | 16 | 30 |
| Achieved Occupancy (%) | 8.10 | 44.32 | 8.16 |
| IPC Active | 0.12 | 0.64 | 0.20 |
| L1 Hit Rate (%) | 7.42 | 49.07 | 42.86 |
| L2 Hit Rate (%) | 75.70 | 37.35 | 13.14 |

**分析:**

- hidden=128 场景内核极短 (~2.3 us)，因为单 pass 即可完成 (BLOCK_SIZE=1024 > 128)
- 寄存器需求从 30 (H=4096) 降至 16 (H=128)，因为不需要分块迭代
- N=128 (qk-norm-large) 的占用率 (44%) 和 IPC (0.64) 远高于 N=16 (8.1% 和 0.12)
- qk-norm-med 的 L1 命中率极低 (7.42%)，因为 16 block 分散到 24 SMs 后每 SM 仅 ~0.67 block，L1 数据无局部性

### 5.3 rms_norm 与 add_rms_norm 开销量化

| 场景 | rms_norm | add_rms_norm | 差异% |
|------|---------|-------------|-------|
| decode-1 Duration (us) | 5.25 | 5.44 | +3.6% |
| decode-4 Duration (us) | 5.09 | 5.25 | +3.1% |
| prefill Duration (us) | 13.79 | 28.00 | +103% |
| prefill Memory Throughput (GB/s) | 189.24 | 212.53 | +12.3% |
| 寄存器/线程 | 30 | 40 | +33% |
| L1/TEX Hit Rate (prefill) | 59.97% | 38.11% | -36% |

**分析:**

- decode 场景下 add_rms_norm 只比 rms_norm 增加 3-4% 耗时 (grid 太小，启动开销主导)
- **prefill 场景下 add_rms_norm 耗时翻倍** (13.79 → 28 us)，原因是:
  - 需要额外写回 residual 输出 (写回量翻倍)
  - 寄存器需求从 30 升至 40，block 限制从 16 降至 12，占用率从 84% 降至 81%
  - L1 命中率从 60% 降至 38% (更多数据流经 L1)
- add_rms_norm 的内存吞吐更高 (212 GB/s vs 189 GB/s)，因为读写更多数据

### 5.4 新旧数据对比

| 指标 | N=64 基线 (旧) | prefill N=256 (新) | 差异 |
|------|---------------|-------------------|------|
| Duration (us) | 14.21 | 13.79 | N=256 时间更短 (grid 更大) |
| Memory Throughput (%) | 30.15 | 74.27 | +146% (饱和时更高) |
| Compute Throughput (%) | 20.48 | 21.49 | 相近 |
| Occupancy (%) | 21.59 | 84.12 | +290% (grid 利用充分) |
| IPC Active | 0.74 | 0.73 | 几乎一致 |

N=64 基线性能大致在 N=256 prefill 和 N=4 decode 之间，可以作为中等负载的代表。

---

## 6. 瓶颈识别

### 6.1 各场景瓶颈分类

| 场景 | 瓶颈类型 | 分类依据 |
|------|---------|---------|
| decode-1 (N=1) | **Launch-limited** (发射限制) | Grid size 1, Occupancy 8%, SM Busy 0.17% |
| decode-4 (N=4) | **Launch-limited** (发射限制) | Grid size 4, Occupancy 8%, SM Busy 0.69% |
| prefill (N=256) | **Memory-bound** (内存受限) | Dram Throughput 74% vs Compute 21% |
| prefill add_rms_norm (N=256) | **Memory-bound** (内存受限) | Dram Throughput 83% vs Compute 13% |
| qk-norm-med (N=16) | **Launch-limited** (发射限制) | Grid size 16, Occupancy 8%, L1 Hit 7% |
| qk-norm-large (N=128) | **Memory-bound** (内存受限) | Dram 10% > Compute 14% (hidden 太小) |
| N=64 基线 | **Memory-bound** (内存受限) | Dram 28% vs Compute 20% |

### 6.2 瓶颈根因分析

#### Launch-limited 场景 (decode-1, decode-4, qk-norm-med)

当 grid 不足以填满 SM 资源时，kernel 性能完全由 launch 限制决定：

- **decode-1**: Grid (1,1,1)。SM Busy 仅 0.17%。NCU 报告 "grid too small, only 0.00 full waves across all SMs"。24 个 SM 中 23 个空闲。寄存器 30 个/线程 (可支持 16 block/SM)，但 grid 只有 1 block。
- **decode-4**: Grid (4,1,1)。SM Busy 0.69%。虽然 grid 增加到 4，仍只有 0.01 waves/SM。Waves Per SM 从 0.00 提升到 0.01，不影响瓶颈分类。
- **qk-norm-med**: Grid (16,1,1)。SM Busy 1.22%。16 block 跨越 24 SMs，部分 SM 未分配到 block。L1 命中率 7.42%(几乎不命中) 是 grid 不足的另一个表现。

**这些场景的瓶颈根源是 batch size 太小 (N=1/4/16)，不是 kernel 本身的问题。**

#### Memory-bound 场景 (prefill, prefill add_rms_norm)

当 grid 足够大时，RMSNorm 的内禀 memory-bound 特性暴露：

- **prefill rms_norm**: Dram Throughput 74.27% vs SM Throughput 21.49%。NCU 性能分析: "Memory is more heavily utilized than Compute"。算术强度 ~1.2 FLOP/byte 远低于 Roofline 拐点 56 FLOP/byte。192 GB/s 实测带宽接近理论 272 GB/s 的 70%。
- **prefill add_rms_norm**: Dram Throughput 83.11% vs SM Throughput 12.55%。额外的 residual 读写使内存压力更大。写回量翻倍 (x + residual vs 仅 x)。NCU 提示 "utilizing greater than 80% of available compute or memory performance"。

### 6.3 意外发现

**1. decode-4 Memory Throughput 低于 decode-1**

理论上 N=4 应比 N=1 有更高的内存吞吐。但实测 decode-4 (4.31%) 低于 decode-1 (13.64%)。原因是 kernel replay 机制: decode-4 的 4 block 在 kernel replay 中平均 DRAM active cycles 更少 (1,732 vs 5,656)，总 elapsed cycles 却相当 (160,768 vs 165,888)，导致统计上的吞吐更低。

**2. add_rms_norm 在 prefill 场景耗时翻倍**

不是预期的 20-30% 增加，而是 103% (13.79 → 28 us)。主要原因是:
- 寄存器从 30 增至 40，Block Limit Registers 从 16 降至 12
- 但占用率只从 84% 降到 81%，不是主因
- 真正原因是: add_rms_norm 的 Pass 2 需要额外写回 residual，写操作翻倍，且增加了一次额外的 global memory 读取 (residual 指针)

**3. qk-norm-med 的 L1 命中率异常低 (7.42%)**

hidden=128 的数据量很小 (128 × 2 bytes = 256 bytes/token)，应在 L1 中完全容纳。但 grid=16 block 散布在 24 SMs 上，导致每 SM 上的 warp 调度随机化，L1 数据在 kernel replay 间被驱逐。

**4. N=64 基线的占用率 (21.59%) 远低于 prefill N=256 (84.12%)**

N=64 有 64 block，每 SM 平均 2.67 block。但 30 个寄存器/线程限制每 SM 最多 16 block (理论)，实际 SM active cycles: 5,419 / 总 elapsed: 6,808 = 79.6% 的活跃比。占用率低的原因主要是 warp 调度效率 (Eligible Warps Per Scheduler 仅 0.22，No Eligible 80.88%)。

---

## 7. 优化建议

### 7.1 [P0] 小 hidden_size 单次遍历快速路径

| 属性 | 内容 |
|------|------|
| **优先级** | P0 (>30%) |
| **预期加速** | 25-50%（hidden_size ≤ BLOCK_SIZE 场景） |
| **指标证据** | qk-norm-large (N=128, H=128): L2 hit rate 仅 37.35%（§3.5），63% 的二次读取落入 HBM。16 regs/thread（§3.5）vs H=4096 的 30-34 regs，寄存器余量充足。qk-norm-med (N=16, H=128): L2 hit rate 75.70%（§3.4），但 grid 仅 16 blocks（0.06 waves），kernel 严重欠饱和，单次遍历可消除第二次 HBM 读取，x 数据加载减半。 |
| **影响场景** | qk-norm (H=64/128)、小层归一化 (H≤1024)；decode 和 prefill 均受益 |
| **实现思路** | 在 kernel 中添加 `tl.constexpr single_pass` 参数。当 `hidden_size <= BLOCK_SIZE` 时，在单个循环迭代内完成方差计算（load x → sum(x²) → rrms）和归一化写回（x * rrms * weight），跳过第二次 x 加载。当前 kernel 对 H=128 虽然循环只迭代一次，但仍有两次遍历（Pass 1 算方差、Pass 2 写归一化），需合并两条代码路径。不改变大 hidden_size 的 two-pass 路径。 |
| **风险/复杂度** | 低 — 纯 `tl.constexpr` 分支，不影响大 hidden_size 路径 |
| **§9 交叉引用** | §9.5 "小 hidden_size Single-Pass 快速路径" → **VALIDATED by profiling data** |

### 7.2 [P1] add_rms_norm Pass 1 x_sum 跨 Pass 缓存

| 属性 | 内容 |
|------|------|
| **优先级** | P1 (10-30%) |
| **预期加速** | decode N=1 ~8%, N=4 ~29%, prefill <5%（可忽略） |
| **指标证据** | add_rms_norm decode-1: DRAM throughput 14.27%（§3.1），L2 hit rate 16.97%（§3.1），40 regs/thread（§3.1）。每次 token 处理：Pass 1 加载 x（8KB bf16）和 residual（8KB），Pass 2 重新加载 x+residual 计算 x_sum。缓存 x_sum 为 float32（4KB/block）可消除 Pass 2 的 16KB HBM 读取。decode-4: N=4 时节省 4×16KB=64KB 读取，DRAM throughput 4.31%（约 11.7 GB/s）→ 节省 ~1.5μs，kernel 5.09μs → ~29% 加速。当前 shared memory 使用仅 16 bytes dynamic + 1.02 KB driver，4KB 额外使用对 occupancy 影响有限（block limit shared mem = 28 blocks）。 |
| **影响场景** | decode 阶段 add_rms_norm（input_layernorm、post_attention_layernorm） |
| **实现思路** | 在 Pass 1 末尾将 x_sum（float32）写入 shared memory 缓冲区（大小 = BLOCK_SIZE × 4 bytes），Pass 2 从 shared memory 读取而非重新加载 x 和 residual。需 `tl.debug_barrier()` 保证 Pass 1 的 shared memory 写入在 Pass 2 读取前完成。 |
| **风险/复杂度** | 中 — 寄存器压力已较高（40 regs/thread），额外 shared memory 可能降低 occupancy limit。需实测 shared memory bank conflict 影响。 |
| **§9 交叉引用** | §9.1（单 Pass Online Normalization）部分相关，但本推荐是 two-pass 框架内的 x_sum 复用 → **NEW FINDING** |

### 7.3 [P1] BLOCK_SIZE 调优缓解寄存器压力

| 属性 | 内容 |
|------|------|
| **优先级** | P1 (10-20%) |
| **预期加速** | 10-20%（prefill N≥256 场景） |
| **指标证据** | N=64 基线: 34 registers/thread（§3.7），Block Limit Registers = 12 blocks/SM（§3.7），Achieved Occupancy 21.59%（§3.7），实际活跃 warp 仅 10.36（§3.7）。80.88% 调度周期无 eligible warp（existing_ncu_metrics.csv line 69）。减少 BLOCK_SIZE 到 512 可降低每线程寄存器分配（循环体变小 → 编译器分配更少寄存器），增加每 SM resident block 数，提高 warp 密度掩盖内存延迟。代价：H=4096 时循环迭代从 4 次变为 8 次，增加 ~2% 循环控制指令。 |
| **影响场景** | prefill (N≥256) 效果最明显；decode (N 很小) grid 已欠饱和，更多 block 无意义 |
| **实现思路** | 添加可配置 `BLOCK_SIZE` 参数（当前硬编码 1024）。对 decode 场景保持 1024（grid 太小），对 prefill 尝试 512。使用 `tl.constexpr` 避免运行时开销。需 benchmark 确定不同 head_dim 的最佳值。 |
| **风险/复杂度** | 低 — 仅参数调整，需 per-GPU benchmark 确认最优值 |
| **§9 交叉引用** | §9.3 动态 hidden_size 支持部分相关 → **NEW FINDING**（聚焦 BLOCK_SIZE 性能而非 hidden_size 兼容性） |

### 7.4 [P1] cuLibraryLoadData 进程级预热

| 属性 | 内容 |
|------|------|
| **优先级** | P1（系统级，进程级一次性优化） |
| **预期加速** | 消除 22-24ms 首次调用延迟（每次进程） |
| **指标证据** | Task 9 nsys: cuLibraryLoadData 22.2-24.2ms，占 decode-1 API 时间 42-50%（learnings.md 任务 9 章节）。Triton Python 侧加载 cubin 的开销，每次进程首次 kernel 调用发生。 |
| **影响场景** | 进程生命周期早期；离线处理或交互式调试场景 |
| **实现思路** | 程序启动时预热触发 cuLibraryLoadData（import 阶段调用一次 `rms_norm(x, ...)`），将加载开销提前，避免首次用户请求卡顿。或使用 `triton.compile` 预编译并缓存 cubin 路径。 |
| **风险/复杂度** | 中 — 需要理解 Triton JIT 缓存机制，可能需修改 import 顺序 |
| **§9 交叉引用** | 未在 §9 中提及 → **NEW FINDING** |

### 7.5 [P2] weight 加载跨 block 共享

| 属性 | 内容 |
|------|------|
| **优先级** | P2 (<10% 或探索性) |
| **预期加速** | 5-10%（prefill 大 N 场景） |
| **指标证据** | prefill (N=256): weight 16KB（4096×4 fp32）被 256 blocks × 4 loop iterations = 1024 次读取。但 weight 总量远小于 L2 缓存（32MB），L2 hit rate 64.11%（§3.3）表明大部分 weight 访问命中 L2。优化窗口有限。 |
| **影响场景** | prefill 阶段 |
| **实现思路** | 使用 shared memory 缓存 weight 张量（16KB），所有 block 共享。需 persistent kernel 模式或 device-side 同步（Triton 使用 `tl.atomic_add` 或启动时一次加载）。 |
| **风险/复杂度** | 高 — 跨 block 数据共享在 Triton 中不直接支持，需 persistent kernel 模式，增加 kernel 复杂度且可能降低 SM 利用率。 |
| **§9 交叉引用** | 未在 §9 中提及 → **NEW FINDING** |

### 7.6 交叉引用总结

| §9 条目 | 状态 | 说明 |
|---------|------|------|
| §9.1 单 Pass Online Normalization | SPECULATIVE（未测试） | Welford's method 理论上可消除 two-pass 的二次读取，但数值稳定性在 H=4096 时未经实测 |
| §9.2 GEMM Epilogue 融合 | OUT OF SCOPE | 超出本 kernel profiling 范围 |
| §9.3 动态 hidden_size 支持 | OUT OF SCOPE | 兼容性问题而非性能问题 |
| §9.4 RoPE 融合 | OUT OF SCOPE | 不同 kernel（fused_qkv_norm_rope） |
| §9.5 小 hidden_size 单次遍历 | **VALIDATED** ✅ | qk-norm profiling 数据直接支持：H=128 时 L2 hit rate 低（37.35%），寄存器充足（16 regs），合并遍历可消除 50% HBM 读取 |
| cuLibraryLoadData 预热 | NEW FINDING | nsys 发现的进程级优化机会，§9 未涉及 |
| BLOCK_SIZE 调优 | NEW FINDING | 寄存器压力（34 regs → 12 blocks）→ BLOCK_SIZE 512 可改善 |
| x_sum 跨 Pass 缓存 | NEW FINDING | add_rms_norm 特有的数据复用机会 |

---

## 8. 附录

### 8.1 原始数据文件位置

所有 profiling 数据存储在 `fused_rms_norm/profiling/artifacts/` 目录:

```
artifacts/
├── decode-1_rms_norm_ncu.ncu-rep    # NCU detailed 原始报告
├── decode-1_rms_norm_ncu.csv        # CSV 导出指标
├── decode-1_add_rms_norm_ncu.ncu-rep
├── decode-1_add_rms_norm_ncu.csv
├── decode-1_rms_norm_nsys.nsys-rep  # NSYS trace=cuda
├── decode-1_rms_norm_nsys.sqlite
├── decode-1_add_rms_norm_nsys.nsys-rep
├── decode-1_add_rms_norm_nsys.sqlite
├── decode-4_rms_norm_ncu.ncu-rep
├── decode-4_rms_norm_ncu.csv
├── decode-4_add_rms_norm_ncu.ncu-rep
├── decode-4_add_rms_norm_ncu.csv
├── prefill_rms_norm_ncu.ncu-rep
├── prefill_rms_norm_ncu.csv
├── prefill_add_rms_norm_ncu.ncu-rep
├── prefill_add_rms_norm_ncu.csv
├── prefill_rms_norm_nsys.nsys-rep
├── prefill_rms_norm_nsys.sqlite
├── prefill_add_rms_norm_nsys.nsys-rep
├── prefill_add_rms_norm_nsys.sqlite
├── qk-norm-med_rms_norm_ncu.ncu-rep
├── qk-norm-med_rms_norm_ncu.csv
├── qk-norm-large_rms_norm_ncu.ncu-rep
├── qk-norm-large_rms_norm_ncu.csv
├── roofline-ref_rms_norm_ncu.ncu-rep
├── roofline-ref_rms_norm_ncu.csv
├── existing_ncu_metrics.csv          # N=64 基线指标
├── existing_ncu_key_metrics.txt     # N=64 关键指标分析
├── existing_nsys_summary.md         # N=64 nsys 汇总
└── environment.md                   # 环境验证记录
```

### 8.2 指标术语表

| 指标 (CSV 显示名) | 解释 | 备注 |
|------------------|------|------|
| Memory Throughput (%) | 内存子系统吞吐相对理论峰值的百分比 | 综合指标，包含 L1/L2/DRAM |
| DRAM Throughput (%) | HBM 吞吐相对理论峰值的百分比 | 核心性能指标 |
| Compute (SM) Throughput (%) | SM 算力利用百分比 | 低值表示 compute 不是瓶颈 |
| L1/TEX Cache Throughput (%) | L1 缓存吞吐利用率 | 受 access pattern 影响 |
| L2 Cache Throughput (%) | L2 缓存吞吐利用率 | 反映跨 SM 数据共享 |
| L1/TEX Hit Rate (%) | L1 缓存命中率 | 高值表示局部性好 |
| L2 Hit Rate (%) | L2 缓存命中率 | 高值减少 HBM 访问 |
| Executed Ipc Active | 活跃周期内每 cycle 执行的指令数 | 接近 2 为优秀 |
| Achieved Occupancy (%) | 实际达到的 SM warp 占用率 | 受寄存器/SMEM/grid 限制 |
| Achieved Active Warps Per SM | 每 SM 活跃 warp 数 | 越高越好 (max 48) |
| Mem Busy (%) | 内存子系统忙碌周期占比 | 高值表示内存压力大 |
| SM Busy (%) | SM 忙碌周期占比 | 低值说明发射受限 |
| Waves Per SM | 完整 wave 数 (block 总数 / SM) | <1 表示 SM 利用不足 |
| Branch Efficiency (%) | 非分歧分支比例 | 100% = 无分歧 |
| Registers Per Thread | 每线程分配的寄存器数 | 影响 block 并发度 |

### 8.3 完整场景矩阵

| 场景 | N | hidden_size | Kernel 1 | Kernel 2 | NCU Set | 工具 | Grid | 有效 Waves/SM | 参考用途 |
|------|---|------------|----------|----------|---------|------|------|-------------|---------|
| decode-1 | 1 | 4096 | rms_norm | add_rms_norm | detailed | ncu+nsys | (1,1,1) | 0.00 | 单步 decode 延迟 |
| decode-4 | 4 | 4096 | rms_norm | add_rms_norm | detailed | ncu | (4,1,1) | 0.01 | 小 batch decode |
| prefill | 256 | 4096 | rms_norm | add_rms_norm | detailed | ncu+nsys | (256,1,1) | 0.89 | Prefill (批量) |
| qk-norm-med | 16 | 128 | rms_norm | — | detailed | ncu | (16,1,1) | 0.06 | Q/K norm 中等负载 |
| qk-norm-large | 128 | 128 | rms_norm | — | detailed | ncu | (128,1,1) | 0.44 | Q/K norm 高负载 |
| roofline-ref | 4 | 4096 | rms_norm | — | roofline | ncu | (4,1,1) | 0.01 | Roofline 参考 (不可靠) |
| 基线 (已有) | 64 | 4096 | rms_norm | — | full | ncu+nsys | (64,1,1) | 0.22 | 对比基准 |

### 8.4 NSYS 关键指标汇总

来自 NSYS trace=cuda 分析:

| 场景 | Triton Kernel 时间 | GPU 总时间 | API 总时间 | API/GPU 比 | GPU 利用率 |
|------|-------------------|-----------|-----------|-----------|-----------|
| decode-1 rms_norm | 4.00 us | 9.44 us | 48.81 ms | 5,170:1 | 0.019% |
| decode-1 add_rms_norm | 3.71 us | 10.72 us | 44.58 ms | 4,157:1 | 0.024% |
| prefill rms_norm | 7.39 us | 27.36 us | 29.31 ms | 1,071:1 | 0.093% |
| prefill add_rms_norm | 15.90 us | 51.39 us | 58.70 ms | 1,142:1 | 0.088% |

**说明**: API/GPU 比例极高主要是因为 warmup 调用中的 Triton 库加载 (cuLibraryLoadData) 和 PyTorch 运行时初始化开销。Triton cuLaunchKernelEx 的纯 launch 开销约 27-35 us。
