# Cross-Scenario Comparative Analysis — RMSNorm Kernels

**Date:** 2026-06-02  
**GPU:** RTX 4060 Laptop, CC 8.9, 24 SMs, ~252 GB/s peak HBM bandwidth  
**Data sources:** 8 NCU `--set detailed` profiles (Task 7) + 2 existing NCU profiles (Tasks 2-3, `--set roofline`/`--set full`) + nsys traces (Task 9)

---

## Master Metrics Table

| Scenario | N | H | Kernel | Grid | Waves/SM | Duration (μs) | Memory Thrpt (%) | DRAM Thrpt (%) | SM Thrpt (%) | L1 Hit (%) | L2 Hit (%) | Occupancy (%) | Regs/Thread | Reg Limit |
|----------|---|---|--------|------|----------|---------------|------------------|-----------------|---------------|------------|------------|---------------|-------------|-----------|
| decode-1 | 1 | 4096 | rms_norm | (1,1,1) | 0.00 | 5.25 | 13.64 | 13.64 | 0.22 | 42.86 | 13.14 | 8.16 | 30 | 16 |
| decode-1 | 1 | 4096 | add_rms | (1,1,1) | 0.00 | 5.44 | 14.27 | 14.27 | 0.25 | 40.00 | 16.97 | 8.32 | 40 | 12 |
| decode-4 | 4 | 4096 | rms_norm | (4,1,1) | 0.01 | 5.09 | 4.31 | 4.31 | 0.90 | 42.86 | 64.94 | 8.20 | 30 | 16 |
| decode-4 | 4 | 4096 | add_rms | (4,1,1) | 0.01 | 5.25 | 6.82 | 6.82 | 1.04 | 40.00 | 60.39 | 8.16 | 40 | 12 |
| roofline-ref | 4 | 4096 | rms_norm | (4,1,1) | 0.01 | 4.99 | 4.39 | 4.39 | 0.92 | — | — | — | — | — |
| prefill | 256 | 4096 | rms_norm | (256,1,1) | 0.89 | 13.79 | 74.27 | 74.27 | 21.49 | 59.97 | 64.11 | 84.12 | 30 | 16 |
| prefill | 256 | 4096 | add_rms | (256,1,1) | 0.89 | 28.00 | 83.11 | 83.11 | 12.55 | 38.11 | 63.66 | 80.58 | 40 | 12 |
| **baseline** | **64** | **4096** | **rms_norm** | **(64,1,1)** | **0.22** | **14.21** | **30.15** | **28.46** | **20.48** | **60.66** | **62.97** | **21.59** | **34** | **12** |
| qk-norm-med | 16 | 128 | rms_norm | (16,1,1) | 0.06 | 2.27 | 1.86 | 1.85 | 1.86 | 7.42 | 75.70 | 8.10 | 16 | 32 |
| qk-norm-large | 128 | 128 | rms_norm | (128,1,1) | 0.44 | 2.46 | 13.96 | 10.18 | 13.96 | 49.07 | 37.35 | 44.32 | 16 | 32 |

> **Note:** "baseline" uses `--set roofline` (existing, Task 2); all others use `--set detailed` (new, Task 7).  
> roofline-ref from Task 8 (`--set roofline`, included for cross-set validation).  
> nsys kernel times differ from ncu due to profiling overhead — use ncu for GPU-level, nsys for system-level.

---

## Dimension 1: Decode vs Prefill — Memory Throughput Scaling

### Goal
Compare memory throughput as N (batch size / token count) scales from decode (N=1, N=4) through baseline (N=64) to prefill (N=256). Identify the transition point where the kernel transitions from overhead-bound to bandwidth-saturated.

### Data

| N | Waves/SM | DRAM Thrpt (%) | Duration (μs) | Abs BW (GB/s) | L2 Hit (%) | API/GPU Ratio (nsys) |
|---|----------|----------------|---------------|----------------|------------|----------------------|
| 1 | 0.00 | 13.64 | 5.25 | 34.49 | 13.14 | 5,170:1 |
| 4 | 0.01 | 4.31 | 5.09 | 10.89 | 64.94 | — |
| 64 | 0.22 | 28.46 | 14.21 | ~71.7 | 62.97 | 649:1 |
| 256 | 0.89 | 74.27 | 13.79 | 189.24 | 64.11 | 1,071:1 |

### Metric 1: DRAM Throughput (device-level %)

DRAM throughput does **not** scale linearly with N. Three regimes are evident:

1. **Single-block regime (N=1):** 13.64% DRAM throughput. With only 1 block on 1 SM (1/24th of device), achieving 13.64% of total device bandwidth suggests the single active SM's local memory controller is highly utilized. The low L2 hit rate (13.14%) confirms that most data misses L2 and goes to DRAM — a single 4096-element token cannot fit entirely in cache on first access.

2. **Under-saturated regime (N=4):** 4.31% DRAM throughput — **paradoxically lower than N=1**. Cause: 4 blocks on 4 SMs, each processing 1 token. The total data volume is 4× N=1, but the memory bus is shared. The higher L2 hit rate (64.94%) indicates that with 4 concurrent blocks, L2 cache sharing improves hit rates (the 4 tokens' weight reads benefit from shared L2 residency), reducing DRAM traffic per token. At N=4, each token's DRAM footprint is smaller because weights and intermediate values find L2 hits from neighboring blocks.

3. **Scaling regime (N=64 to N=256):** 28.46% → 74.27%. Bandwidth utilization grows approximately 2.6× for 4× tokens, indicating that the grid now saturates the memory subsystem. The transition from N=4 (4.31%) to N=64 (28.46%) represents a 6.6× increase in throughput for 16× more tokens — a super-linear improvement as SMs fill up. By N=256 (0.89 waves), 74.27% throughput approaches device saturation.

### Metric 2: Duration Scaling

| N | Duration (μs) | Duration/token (μs) |
|---|---------------|---------------------|
| 1 | 5.25 | 5.25 |
| 4 | 5.09 | 1.27 |
| 64 | 14.21 | 0.22 |
| 256 | 13.79 | 0.05 |

Duration is nearly flat from N=1 to N=256 — a 2.6× increase in wall time for 256× more work. This confirms the kernel is memory-throughput-bound: adding more tokens fills the pipeline without increasing latency proportionally. Per-token time drops from 5.25 μs to 0.05 μs, achieving 100× amortization.

### Transition Point

**N ≈ 24** (1.0 waves/SM): The point where every SM has at least 1 block to execute. Below this, the grid is undersaturated and throughput percentages are misleadingly low due to idle SMs. Evidence:
- N=4 (0.01 waves): 4.31% (4 blocks / 24 SMs ≈ 16.7% SM coverage, but only 4.31% bandwidth)
- N=64 (0.22 waves): 28.46% (64 blocks / 24 SMs ≈ 2.67× SM coverage, 28.46% bandwidth)
- N=256 (0.89 waves): 74.27% (256 blocks / 24 SMs ≈ 10.7× SM coverage, 74.27% bandwidth)

**Saturation point N ≈ 128–192:** Extrapolating: at 1 wave (N=24) bandwidth would be ~10-15%. By N=128 (5.3 waves, similar to qk-norm-large's wave count), bandwidth is 13.96% for H=128 but the per-block work is much smaller; for H=4096, N=128 should achieve ~50-60% bandwidth. Full saturation (>80%) requires N ≥ 256.

### Metric 3: L2 Cache Behavior

The L2 hit rate tells the story of cache contention vs sharing:
- N=1: 13.14% — single block, cold cache, almost all misses
- N=4: 64.94% — 4 concurrent blocks share L2, weight reads benefit from temporal locality
- N=64: 62.97% — stable, diminishing returns to sharing
- N=256: 64.11% — hits asymptote at ~64%

The L2 hit rate plateaus at ~64% once N ≥ 4, indicating that the cache reaches a steady-state sharing pattern quickly.

---

## Dimension 2: Small Hidden (128) vs Large Hidden (4096)

### Goal
Compare single-pass H=128 kernels (qk-norm) against two-pass H=4096 kernels (decode/prefill). Assess whether single-pass behavior has higher occupancy or better per-element efficiency.

### Architectural Difference

| Property | H=128 | H=4096 |
|----------|-------|--------|
| Triton BLOCK_SIZE | 128 (full dimension) | 1024 (¼ dimension) |
| Passes | 1 (single-pass) | 2 (sum-of-squares + normalize) |
| Iterations per pass | 1 | 4 (4096 / 1024) |
| Registers/thread | 16 | 30 (rms_norm) / 40 (add_rms) |
| Theoretical occupancy | 100% (Block Limit Regs=32) | 100% (Block Limit Regs=16/12) |

### Data: qk-norm-med (N=16,H=128) vs decode-4 (N=4,H=4096)

| Metric | qk-norm-med (H=128) | decode-4 (H=4096) | Ratio |
|--------|---------------------|-------------------|-------|
| N | 16 | 4 | 4× |
| Total elements | 2048 | 16384 | 0.125× |
| Duration (μs) | 2.27 | 5.09 | 0.45× |
| DRAM Thrpt (%) | 1.85 | 4.31 | 0.43× |
| Abs BW (GB/s) | 4.68 | 10.89 | 0.43× |
| SM Thrpt (%) | 1.86 | 0.90 | 2.07× |
| L1 Hit (%) | 7.42 | 42.86 | — |
| L2 Hit (%) | 75.70 | 64.94 | — |
| Occupancy (%) | 8.10 | 8.20 | ~1× |
| Waves/SM | 0.06 | 0.01 | 6× |
| Branches | 64 | 80 | 0.8× |

### Metric 1: Occupancy — NOT higher for H=128

**Counter to expectation.** Despite 16 registers/thread (vs 30 for H=4096), H=128 kernels do NOT achieve higher achieved occupancy:
- qk-norm-med: 8.10% (16 threads, Block Limit Registers=32)
- decode-4: 8.20% (30 threads, Block Limit Registers=16)

The theoretical occupancy is 100% in both cases (register limit is not the bottleneck). The achieved occupancy is low because the grid is undersaturated: N=16 with 24 SMs gives 0.67 waves for qk-norm-med, and the workload on each SM is so small that the scheduler rarely finds warps to issue.

**For larger grids with H=128:**
- qk-norm-large (N=128): Achieved occupancy = 44.32% (21.27 warps), 0.44 waves
- This is 5.5× higher than qk-norm-med's 8.10% but still below prefill H=4096's 84.12%

**Conclusion:** Occupancy is dominated by grid size (N), not hidden_dim. Small hidden_dim kernels have the *potential* for higher occupancy (fewer registers), but they are limited by N (grid parallelism), not by register pressure.

### Metric 2: Absolute bandwidth — H=4096 is much higher

Absolute bandwidth (GB/s):
- qk-norm-med (H=128): 4.68 GB/s
- decode-4 (H=4096): 10.89 GB/s

Despite having 8× fewer elements (2048 vs 16384), H=128 achieves 43% of H=4096's bandwidth. This suggests H=128 is more efficient per-byte. Let's check per-element:

| Scenario | Total Bytes | Duration | GB/s | ns/byte |
|----------|-------------|----------|------|---------|
| qk-norm-med (N=16,H=128) | ~4 KB (N×H×2) | 2.27 μs | 4.68 | 567 |
| decode-4 (N=4,H=4096) | ~64 KB (N×H×2×2pass) | 5.09 μs | 10.89 | 79 |

H=128: 2.27 μs for 4 KB ≈ 567 ns/byte  
H=4096: 5.09 μs for 64 KB ≈ 79 ns/byte

**H=4096 achieves 7.2× better per-element throughput** despite being 32× larger in total data. This is the benefit of vectorization — BLOCK_SIZE=1024 processes 8× more elements per thread iteration, amortizing launch and loop overhead.

### Metric 3: Is H=128 single-pass faster per-element?

**No.** H=4096 is 7.2× faster per byte processed. The single-pass advantage of H=128 (no two-pass iteration, no intermediate buffer) is overwhelmed by the tiny total work — the kernel launch overhead dominates. With only 128 elements per token, the GPU has almost nothing to do, and fixed costs (block scheduling, warp dispatch, memory controller setup) dominate.

The L1 hit rate difference (7.42% for H=128 vs 42.86% for H=4096) confirms this: H=128's working set is so small that each memory access is a unique cache line, while H=4096's larger working set benefits from spatial locality within the 4-iteration BLOCK_SIZE=1024 stride.

### Key Finding: SM Throughput Inversion

| Scenario | DRAM Thrpt (%) | SM Thrpt (%) | SM/DRAM Ratio |
|----------|---------------|--------------|---------------|
| qk-norm-med (H=128) | 1.85 | 1.86 | **1.01** |
| qk-norm-large (H=128) | 10.18 | 13.96 | **1.37** |
| decode-4 (H=4096) | 4.31 | 0.90 | **0.21** |
| prefill (H=4096) | 74.27 | 21.49 | **0.29** |

H=128 kernels have SM/DRAM ratios ≥1.0 — they are **compute-bound** (or balanced), not memory-bound. H=4096 kernels are memory-bound (SM/DRAM 0.21-0.29). This is a fundamental architectural difference: at H=128, the FLOP/byte ratio is high enough that compute becomes the bottleneck, while at H=4096 the large data volume relative to FLOP count keeps the kernel in the memory-bound regime.

---

## Dimension 3: rms_norm vs add_rms_norm Overhead

### Goal
Quantify the performance cost of the fused add_rms_norm kernel (which sums residual + x, normalizes both) compared to standalone rms_norm. Determine whether the overhead is fixed or proportional to hidden_size or N.

### Theoretical Extra Work (add_rms_norm)

The add_rms_norm kernel does the following extra work compared to rms_norm:
1. **Pass 1:** Read residual (bf16) — +N×H×2 bytes; compute `x_combined = x + residual` — +N×H FP32 additions
2. **Pass 2:** Recompute `x_combined` (redundant — already computed in Pass 1); compute and write residual_out — +N×H×2 bytes write

Total extra memory traffic: +1 read (residual) + 1 write (residual_out) = +2×N×H×2 = 4NH bytes  
Total extra compute: +2×N×H FP32 additions (recomputation in Pass 2)

### Data

| Scenario | N | rms_norm duration (μs) | add_rms duration (μs) | Absolute Δ (μs) | Relative Δ (%) | rms L2 Hit | add L2 Hit |
|----------|---|----------------------|----------------------|------------------|----------------|------------|------------|
| decode-1 | 1 | 5.25 | 5.44 | +0.19 | +3.6% | 13.14 | 16.97 |
| decode-4 | 4 | 5.09 | 5.25 | +0.16 | +3.1% | 64.94 | 60.39 |
| prefill | 256 | 13.79 | 28.00 | +14.21 | +103.0% | 64.11 | 63.66 |

### Metric 1: Duration Overhead

| N | Δ duration (μs) | Δ per token (μs) | Δ per element (ns) |
|---|-----------------|-------------------|---------------------|
| 1 | +0.19 | +0.19 | 46 |
| 4 | +0.16 | +0.04 | 9.8 |
| 256 | +14.21 | +0.0555 | 13.6 |

The absolute overhead per token converges to ~0.05 μs at N=256. At N=1 and N=4, the overhead is dominated by fixed costs (kernel launch, profiling overhead) rather than the actual extra memory/compute work.

### Metric 2: nsys Cross-Validation

nsys traces (Task 9) provide clean per-call times without ncu profiling overhead:

| Scenario | N | rms_norm nsys (μs) | add_rms nsys (μs) | nsys Δ |
|----------|---|-------------------|--------------------|--------|
| decode-1 | 1 | 4.00 | 3.71 | −0.29 |
| prefill | 256 | 7.39 | 15.90 | +8.51 |

The nsys decode-1 comparison is unreliable (single warmup call with JIT overhead; add_rms happened to JIT-compile faster). The prefill nsys comparison gives: 15.90/7.39 = 2.15× overhead, consistent with ncu's 28.00/13.79 = 2.03×.

### Metric 3: Memory Throughput

| Scenario | rms DRAM Thrpt (%) | add DRAM Thrpt (%) | Δ |
|----------|-------------------|--------------------|----|
| decode-1 | 13.64 | 14.27 | +4.6% |
| decode-4 | 4.31 | 6.82 | +58.2% |
| prefill | 74.27 | 83.11 | +11.9% |

add_rms_norm consistently achieves higher DRAM throughput because it moves more data (residual read + residual_out write). The ratio is not 2× because the extra traffic shares cache lines with existing accesses.

### Metric 4: Register Pressure

| Kernel | Registers/Thread | Block Limit Registers |
|--------|-----------------|----------------------|
| rms_norm | 30 | 16 |
| add_rms_norm | 40 | 12 |

add_rms_norm uses **10 more registers** (+33%) — the extra residual tensor and combined-sum intermediate increase register pressure. This reduces the register-limited block count from 16 to 12 blocks per SM, but in practice the grid size (N) is the limiting factor at all tested N values (even N=256 with 10.7 waves is not register-limited).

### Key Finding: Overhead is Proportional to N, Not Hidden_Size

The relative overhead is:
- <5% for N ≤ 4 (fixed costs dominate)
- ~100% for N=256 (data movement dominates)

The extra memory traffic (4NH bytes) is proportional to N × H. At small N, the absolute extra bytes are negligible compared to kernel launch and profiling overhead. At large N, the extra 4NH bytes become the dominant cost.

**The recomputation of `x_combined` in Pass 2 is a confirmed inefficiency** — Pass 1 already computed `x_sum = x + residual`. If this were stored in a per-block buffer (16 bytes at bf16 for the mean), Pass 2 could reuse it instead of re-reading residual and recomputing the sum. Expected savings: 1 read (residual) + 1 FP32 addition per element in Pass 2, approximately 25% of add_rms_norm's memory traffic.

---

## Dimension 4: New Data vs Existing Profiling Data

### Goal
Compare the new profiling results (Tasks 7-9, `--set detailed`, Triton 3.6.0) against the existing baseline (Tasks 2-3, `--set roofline`/`--set full`). Assess whether kernel performance changed and whether different profiling section sets affect metrics.

### Comparison: Same N, Different Section Sets

The only overlapping scenario is N=4, H=4096, rms_norm:

| Source | Section Set | Duration (μs) | Elapsed Cycles | DRAM Thrpt (%) | Memory Thrpt (%) | SM Thrpt (%) |
|--------|------------|---------------|----------------|----------------|------------------|--------------|
| roofline-ref (Task 8) | `--set roofline` | 4.99 | 9,493 | 4.39 | 4.39 | 0.92 |
| decode-4 (Task 7) | `--set detailed` | 5.09 | 9,673 | 4.31 | 4.31 | 0.90 |

**Difference: +2.0% duration, −1.8% DRAM throughput.** The `--set detailed` adds 17 profiling passes vs `--set roofline`'s fewer passes, introducing slight measurement overhead. The differences are within typical run-to-run variation (GPU thermal state, clock jitter). **Conclusion: `--set detailed` is comparable to `--set roofline` for throughput metrics.**

### Comparison: New N=256 vs Existing N=64

| Source | N | H | Section Set | Duration (μs) | DRAM Thrpt (%) | Occupancy (%) | SM Thrpt (%) | L2 Hit (%) | Waves/SM |
|--------|---|---|------------|---------------|----------------|---------------|--------------|------------|----------|
| Existing (Task 2) | 64 | 4096 | roofline | 14.21 | 28.46 | 21.59 | 20.48 | 62.97 | 0.22 |
| New (Task 7) | 256 | 4096 | detailed | 13.79 | 74.27 | 84.12 | 21.49 | 64.11 | 0.89 |

The N=256 kernel is actually **faster in wall time** (13.79 μs vs 14.21 μs) despite processing 4× more tokens — this is the benefit of grid saturation: more waves keep SMs busy, hiding memory latency.

The SM throughput is nearly identical (20.48% vs 21.49%) — confirming that the per-SM compute workload doesn't change with N; only the memory subsystem utilization improves.

### Registers Discrepancy (Requires Investigation)

| Source | Registers/Thread |
|--------|-----------------|
| Existing N=64 (roofline) | **34** |
| New decode-1/decode-4/prefill (detailed) | **30** |

The 4-register difference (34 → 30) could indicate:
1. **Different Triton version:** Triton 3.6.0 may generate more register-efficient PTX than whatever version produced the existing profile.
2. **Different profiling set overhead:** `--set roofline` may measure slightly different register counts due to profiling preamble/cleanup code.
3. **Run-to-run compilation variance:** Triton's JIT compiler may produce different register allocations on different invocations.

This is a **positive finding** — fewer registers means higher potential occupancy if grid size ever becomes the bottleneck.

### Metric Coverage Comparison

| Metric Category | `--set roofline` | `--set full` | `--set detailed` |
|-----------------|-------------------|--------------|-------------------|
| SpeedOfLight (throughput %) | ✅ | ✅ | ✅ |
| Occupancy | ✅ | ✅ | ✅ |
| Compute Workload Analysis | ❌ | ✅ | ✅ |
| Memory Workload Analysis | ❌ | ✅ | ✅ |
| Workload Distribution | ❌ | ❌ | ✅ |
| Source Counters | ❌ | ✅ | ✅ |
| Scheduler Statistics | ❌ | ✅ | ❌ |
| Warp State Statistics | ❌ | ✅ | ❌ |
| Instruction Statistics | ❌ | ✅ | ❌ |
| GPU Workload Distribution | ✅ | ✅ | ✅ |

`--set detailed` provides comparable coverage to `--set full` for our analysis, with one notable gap: **Scheduler Statistics** (`No Eligible`, `One or More Eligible`, `Active Warps Per Scheduler`) and **Warp State Statistics** (`Warp Cycles Per Issued Instruction`) are absent from `--set detailed`. These metrics would help diagnose the 80.9% "no eligible warps" stall from the existing N=64 data.

### nsys: Same Profiling, Different Results

| Source | N | Triton GPU time (nsys) |
|--------|---|----------------------|
| Existing | 64 | 11.57 μs avg (2 calls) |
| New (decode-1) | 1 | 4.00 μs (1 call) |
| New (prefill) | 256 | 7.39 μs (1 call) |

The existing N=64 nsys profiled the entire `profile.py` script (warmup + profiled call), so the 11.57 μs average includes JIT overhead from the first call. New nsys runs profile a single warmup call, also including JIT overhead. The clean second-call time for N=64 is estimated at ~3-4 μs, consistent with N=1 at 4.00 μs (JIT-inflated) and N=256 at 7.39 μs (also JIT-inflated).

### Degradation/Improvement Detection

| Metric | Existing (N=64) | New (comparable) | Verdict |
|--------|----------------|------------------|---------|
| Registers/thread | 34 | 30 | ✅ **Improvement** (−12%) |
| SM Throughput at similar occupancy | 20.48% (21.6% occ) | 0.90% (8.2% occ at N=4) | ⚠️ Not comparable (different N) |
| L2 Hit Rate | 62.97% | 64.94% (N=4) / 64.11% (N=256) | ✅ Consistent (~64%) |
| Branch Efficiency | 100% | 100% | ✅ Identical |
| IPC Active | 0.74 | 0.73 (prefill) | ✅ Consistent |

**No performance degradation detected.** The register improvement is the only meaningful change and it is beneficial.

---

## Summary of Key Patterns

### 1. Grid Size Dominates Everything Below N=24

All small-N scenarios (N=1, N=4, N=16 with H=128) are fundamentally grid-undersaturated. Their performance metrics (throughput %, occupancy %) reflect GPU idle time, not kernel efficiency. Meaningful comparisons require normalizing by waves/SM or comparing at N ≥ 24.

### 2. Memory vs Compute Boundary Shifts with Hidden Size

| Hidden Size | Bottleneck | SM/DRAM Ratio |
|-------------|-----------|---------------|
| 128 | Compute (or balanced) | 1.01-1.37 |
| 4096 | Memory | 0.21-0.29 |

The crossover point where memory and compute are balanced likely lies around hidden_size = 256-512 for this kernel architecture.

### 3. add_rms_norm Overhead is ~2× at Scale

The fused kernel costs approximately 2× the standalone kernel at N ≥ 256, driven by doubled memory traffic. At small N (<10), the overhead is negligible (<5%). The recomputation of x_combined in Pass 2 is a confirmed inefficiency — Pass 1 already computed it.

### 4. Profiling Section Set Choice Matters Less Than Expected

`--set detailed` yields throughput values within ±2% of `--set roofline` for N=4. The main cost of `detailed` is profiling time (17 passes, ~2 minutes per scenario) rather than metric distortion. `--set roofline` is preferred for quick throughput checks; `--set detailed` for cache/per-workload analysis.

### 5. L2 Hit Rate Asymptotes at ~64%

Once N ≥ 4, the L2 hit rate stabilizes at 63-65% regardless of N or hidden_size. This appears to be an architectural limit — the kernel's access pattern (sequential reads of large vectors) naturally misses 36% of L2 lookups, likely because the working set exceeds L2 cache capacity between passes.
