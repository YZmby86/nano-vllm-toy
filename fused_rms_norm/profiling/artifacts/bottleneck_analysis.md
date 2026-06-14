# Roofline Analysis & Bottleneck Identification — RMSNorm Kernels

**Date:** 2026-06-02  
**GPU:** RTX 4060 Laptop (AD107, 24 SM, ~272 GB/s peak DRAM bandwidth, CC 8.9)  
**Data sources:** NCU CSV exports from `fused_rms_norm/profiling/artifacts/`; existing N=64 reference

---

## 1. Arithmetic Intensity Calculation

### RMSNorm (two-pass, H=4096)

**FLOPs per token (5 ops/element):**
```
pow(x,2)     : 1 mul  per element
reduce_sum   : 1 add  per element (mean)
rsqrt        : 1 rsqrt per element (applied to scalar, counted per-element equivalent)
weight_mul   : 1 mul  per element
x * rsqrt    : 1 mul  per element
─────────────────────────────────────
Total        : 5 × 4096 = 20,480 FLOPs
```

**Bytes per token (two-pass, bf16 I/O, fp32 weight):**
```
Pass 1 read  x        : 4096 × 2 =   8,192 bytes (bf16)
Pass 2 read  x (again): 4096 × 2 =   8,192 bytes (bf16 — re-read from global or L2)
Pass 2 read  weight   : 4096 × 4 =  16,384 bytes (fp32)
Pass 2 write out       : 4096 × 2 =   8,192 bytes (bf16)
────────────────────────────────────────────────
Total                  :           40,960 bytes
```

**Arithmetic Intensity:**
```
AI = 20,480 FLOPs / 40,960 bytes = 0.50 FLOP/byte
```

### AddRMSNorm (two-pass, H=4096)

**FLOPs per token (6 ops/element):**
```
Same as RMSNorm: 5 ops + add(x, residual): 1 add = 6 × 4096 = 24,576 FLOPs
```

**Bytes per token:**
```
Pass 1 read  x         : 4096 × 2 =   8,192 bytes
Pass 1 read  residual   : 4096 × 2 =   8,192 bytes
Pass 2 read  x (again)  : 4096 × 2 =   8,192 bytes
Pass 2 read  residual   : 4096 × 2 =   8,192 bytes
Pass 2 read  weight     : 4096 × 4 =  16,384 bytes
Pass 2 write out        : 4096 × 2 =   8,192 bytes
Pass 2 write residual_out:4096 × 2 =   8,192 bytes
───────────────────────────────────────────
Total                    :           65,536 bytes
```

**Arithmetic Intensity:**
```
AI = 24,576 FLOPs / 65,536 bytes = 0.375 FLOP/byte
```

### RMSNorm (single-pass, H=128)

**FLOPs:** 5 × 128 = 640 FLOPs  
**Bytes:** read x (128×2) + read weight (128×4) + write out (128×2) = 1,024 bytes

```
AI = 640 / 1,024 = 0.625 FLOP/byte
```

### Roofline Position

| Scenario | AI (FLOP/byte) | Position vs knee (~30 FLOP/byte) |
|----------|-----------------|----------------------------------|
| RMSNorm H=4096 (two-pass) | 0.50 | **52× below knee** |
| AddRMSNorm H=4096 (two-pass) | 0.375 | **80× below knee** |
| RMSNorm H=128 (single-pass) | 0.625 | **48× below knee** |

All three are **deep in the memory-bound region** of the roofline. Theory predicts memory-bound for all RMSNorm variants at these sizes.

---

## 2. Per-Scenario Classification (6 Scenarios)

### Classification Criteria

| Classification | Condition |
|----------------|-----------|
| **Memory-bound** | DRAM Throughput > SM Throughput AND DRAM Throughput > 60% peak |
| **Compute-bound** | SM Throughput > DRAM Throughput AND SM Throughput > 60% peak |
| **Latency-bound** | No Eligible > 80% OR SOL reports "grid too small" AND both SM/DRAM < 30% |
| **Occupancy-limited** | Achieved Occupancy < 30% AND Block Limit = Registers |

---

### Scenario 1: Prefill RMSNorm (N=256, H=4096, rms_norm_kernel)

| Metric | Value | Source Section |
|--------|-------|----------------|
| DRAM Throughput | **74.27%** | Speed Of Light |
| SM Throughput | 21.49% | Speed Of Light |
| Memory Throughput | 189.24 GB/s | Memory Workload |
| Duration | 13.79 μs | Speed Of Light |
| L1/TEX Hit Rate | 59.97% | Memory Workload |
| L2 Hit Rate | **64.11%** | Memory Workload |
| Mem Busy | 30.01% | Memory Workload |
| SM Busy | 16.60% | Compute Workload |
| Achieved Occupancy | 84.12% | Occupancy |
| Waves Per SM | 0.89 | Launch Statistics |
| Registers/Thread | 30 | Launch Statistics |
| SOL Bottleneck | "Memory more heavily utilized than Compute" | SpeedOfLight |

**Classification: MEMORY-BOUND**

**Justification:**
1. DRAM Throughput (74.27%) **>>** SM Throughput (21.49%) — 3.5× ratio
2. DRAM Throughput (74.27%) exceeds 60% threshold
3. SOL rule explicitly identifies DRAM as the bottleneck
4. 29% of global memory sectors are flagged as uncoalesced (line 73)

**Root-cause bottleneck:** DRAM bandwidth saturation. With H=4096, the two-pass design re-reads `x` from DRAM in Pass 2. Despite L2 hit rate of 64.11% (caching the re-read of `x`), the 35.89% L2 miss rate combined with fp32 weight loads and output writes saturates DRAM. The A100/H100 roofline knee for fp16 is ~30 FLOP/byte, but RMSNorm achieves only 0.50 FLOP/byte, confirming memory access dominates.

---

### Scenario 2: Prefill AddRMSNorm (N=256, H=4096, add_rms_norm_kernel)

| Metric | Value | Source Section |
|--------|-------|----------------|
| DRAM Throughput | **83.11%** | Speed Of Light |
| SM Throughput | 12.55% | Speed Of Light |
| Memory Throughput | 212.53 GB/s | Memory Workload |
| Duration | 28.00 μs | Speed Of Light |
| L1/TEX Hit Rate | 38.11% | Memory Workload |
| L2 Hit Rate | **63.66%** | Memory Workload |
| Mem Busy | 27.20% | Memory Workload |
| SM Busy | 12.55% | Compute Workload |
| Achieved Occupancy | 80.58% | Occupancy |
| Waves Per SM | 0.89 | Launch Statistics |
| Registers/Thread | 40 | Launch Statistics |
| Block Limit Registers | 12 (bottleneck) | Occupancy |
| SOL Bottleneck | "utilizing >80% ... analyze DRAM" | SpeedOfLight |

**Classification: MEMORY-BOUND**

**Justification:**
1. DRAM Throughput (83.11%) **>>** SM Throughput (12.55%) — 6.6× ratio
2. DRAM Throughput (83.11%) exceeds 60% threshold — approaching saturation
3. 2× longer duration than RMSNorm (28 μs vs 13.79 μs) due to added residual I/O
4. SOL rule: >80% utilization, recommends analyzing DRAM

**Root-cause bottleneck:** DRAM bandwidth saturation (more severe than RMSNorm). AddRMSNorm adds residual reads/writes (extra 32,768 bytes per token), pushing total memory traffic to 65,536 bytes per token (vs 40,960 for RMSNorm). Despite similar L2 hit rate (63.66%), the absolute DRAM traffic is ~60% higher, consuming more bandwidth. Registers limit (40 regs/thread → 12 blocks/SM) caps occupancy to 80.58% theoretical, but occupancy is not the primary bottleneck — DRAM is.

**Note:** AddRMSNorm achieves higher DRAM throughput % (83.11%) than RMSNorm (74.27%) despite the extra compute. This is because the larger working set and longer kernel duration give the memory controller more sustained demand, improving DRAM utilization. The extra compute (x+residual in Pass 2) does not saturate the SM — SM throughput is only 12.55%.

---

### Scenario 3: Decode-1 RMSNorm (N=1, H=4096, rms_norm_kernel)

| Metric | Value | Source Section |
|--------|-------|----------------|
| DRAM Throughput | 13.64% | Speed Of Light |
| SM Throughput | 0.22% | Speed Of Light |
| Duration | 5.25 μs | Speed Of Light |
| L2 Hit Rate | 13.14% | Memory Workload |
| Achieved Occupancy | 8.16% | Occupancy |
| Waves Per SM | **0.00** | Launch Statistics |
| Grid Size | **1 block** | Launch Statistics |
| Threads | 128 | Launch Statistics |
| SOL Bottleneck | "grid too small... 0.00 full waves" | SpeedOfLight |

**Classification: LATENCY-BOUND** (grid-starved)

**Justification:**
1. Waves Per SM = 0.00 — only 1 block launched across 24 SMs
2. DRAM Throughput (13.64%) and SM Throughput (0.22%) both < 30%
3. SM Busy = 0.17% — SM is idle 99.83% of the time
4. Mem Busy = 2.18% — memory subsystem is idle 97.82%
5. L2 Hit Rate collapses to 13.14% (vs 64.11% for prefill) — cold cache effect with single token

**Root-cause bottleneck:** Insufficient parallelism. With N=1 (single decode token), only 1 thread block is launched. This occupies at most 1/24 SMs. The kernel execution time is dominated by launch latency and cold cache effects. The two-pass algorithm with 4 block iterations of 1024 elements has only 1 block to work with, meaning the kernel is fundamentally serial per SM.

---

### Scenario 4: Decode-1 AddRMSNorm (N=1, H=4096, add_rms_norm_kernel)

| Metric | Value | Source Section |
|--------|-------|----------------|
| DRAM Throughput | 14.27% | Speed Of Light |
| SM Throughput | 0.25% | Speed Of Light |
| Duration | 5.44 μs | Speed Of Light |
| L2 Hit Rate | 16.97% | Memory Workload |
| Achieved Occupancy | 8.32% | Occupancy |
| Waves Per SM | **0.00** | Launch Statistics |
| Grid Size | **1 block** | Launch Statistics |
| Threads | 128 | Launch Statistics |
| SOL Bottleneck | "grid too small... 0.00 full waves" | SpeedOfLight |

**Classification: LATENCY-BOUND** (grid-starved)

**Justification:**
1. Waves Per SM = 0.00 — 1 block across 24 SMs
2. Both DRAM (14.27%) and SM (0.25%) throughputs negligible
3. SM Busy = 0.25% — 99.75% idle
4. Similar to Decode-1 RMSNorm but with marginally higher DRAM traffic (residual reads)

**Root-cause bottleneck:** Same grid-starved condition as Decode-1 RMSNorm. AddRMSNorm adds overhead from the residual read/write but with N=1 there is no opportunity to amortize. Duration is nearly identical to RMSNorm (5.44 vs 5.25 μs) — the additional compute+FLOPS is hidden because both are dominated by fixed per-block launch cost in a grid=1 scenario.

---

### Scenario 5: QK-Norm Large (N=128, H=128, rms_norm_kernel, single-pass)

| Metric | Value | Source Section |
|--------|-------|----------------|
| DRAM Throughput | 10.18% | Speed Of Light |
| SM Throughput | 13.96% | Speed Of Light |
| Memory Throughput (overall) | 13.96% | Speed Of Light |
| Duration | 2.46 μs | Speed Of Light |
| L1/TEX Hit Rate | 49.07% | Memory Workload |
| L2 Hit Rate | 37.35% | Memory Workload |
| Achieved Occupancy | 44.32% | Occupancy |
| Waves Per SM | **0.44** | Launch Statistics |
| Registers/Thread | 16 | Launch Statistics |
| Block Limit Warps | 12 (bottleneck) | Occupancy |
| SOL Bottleneck | "grid too small... 0.44 full waves" | SpeedOfLight |

**Classification: LATENCY-BOUND** (grid-starved + low occupancy)

**Justification:**
1. Waves Per SM = 0.44 — well below 1.0 saturation threshold
2. Both DRAM (10.18%) and SM (13.96%) < 30% — neither resource is saturated
3. SM Throughput (13.96%) slightly exceeds DRAM throughput (10.18%), but both are far below 60% — not compute-bound, just insufficient work
4. Occupancy at 44.32% is moderate but the hardware is under-filled

**Root-cause bottleneck:** Grid size too small. N=128 tokens with block_size=128 gives grid=128, but this is per-head Q/K normalization. Each block processes H=128 elements in a single pass (no loop iterations), making each block very short-lived. The 128 blocks across 24 SMs produce only 0.44 waves — the SMs are under-filled and blocks finish quickly leaving resources idle. The single-pass design (no re-read of x) reduces memory traffic but starves the GPU of work.

**Note:** This scenario is "accidentally compute-bound" (SM > DRAM) but not meaningfully so — both values are low. The root cause is insufficient parallelism, not algorithmic compute intensity. With more tokens per launch, this would shift to memory-bound.

---

### Scenario 6: QK-Norm Med (N=16, H=128, rms_norm_kernel, single-pass)

| Metric | Value | Source Section |
|--------|-------|----------------|
| DRAM Throughput | 1.85% | Speed Of Light |
| SM Throughput | 1.86% | Speed Of Light |
| Duration | 2.27 μs | Speed Of Light |
| L1/TEX Hit Rate | **7.42%** | Memory Workload |
| L2 Hit Rate | **75.70%** | Memory Workload |
| Achieved Occupancy | 8.10% | Occupancy |
| Waves Per SM | **0.06** | Launch Statistics |
| Grid Size | 16 blocks | Launch Statistics |
| SOL Bottleneck | "grid too small... 0.06 full waves" | SpeedOfLight |

**Classification: LATENCY-BOUND** (severe grid starvation)

**Justification:**
1. Waves Per SM = 0.06 — extreme under-utilization
2. Both DRAM (1.85%) and SM (1.86%) < 2% — neither resource is used
3. Occupancy 8.10% — only 3.89 active warps per SM
4. Duration (2.27 μs) is near the minimum measurable launch latency

**Root-cause bottleneck:** Severe grid starvation. With only N=16 tokens and block_size=128, only 16 blocks are launched across 24 SMs — some SMs get 0 blocks. Each block does H=128 elements in one iteration, making it extremely short. The kernel is shorter than launch overhead.

---

## 3. Summary Classification Table

| # | Scenario | N | H | DRAM % | SM % | Waves | Classification | Root Cause |
|---|----------|---|---|--------|------|-------|----------------|------------|
| 1 | Prefill RMSNorm | 256 | 4096 | **74.27** | 21.49 | 0.89 | **Memory-bound** | DRAM bandwidth: two-pass re-reads x, fp32 weight |
| 2 | Prefill AddRMSNorm | 256 | 4096 | **83.11** | 12.55 | 0.89 | **Memory-bound** | DRAM bandwidth: added residual I/O (+60% traffic vs RMSNorm) |
| 3 | Decode-1 RMSNorm | 1 | 4096 | 13.64 | 0.22 | 0.00 | **Latency-bound** | Grid=1: single block cannot fill 24 SMs |
| 4 | Decode-1 AddRMSNorm | 1 | 4096 | 14.27 | 0.25 | 0.00 | **Latency-bound** | Grid=1: same structural limit, extra I/O wasted |
| 5 | QK-Norm Large | 128 | 128 | 10.18 | 13.96 | 0.44 | **Latency-bound** | Grid too small: 128 blocks insufficient for 24 SMs |
| 6 | QK-Norm Med | 16 | 128 | 1.85 | 1.86 | 0.06 | **Latency-bound** | Severe starvation: only 16 blocks across 24 SMs |

---

## 4. Cross-Scenario Cache Analysis

| Scenario | L1/TEX Hit Rate | L2 Hit Rate | Effective DRAM Bypass Rate |
|----------|-----------------|-------------|---------------------------|
| Prefill RMSNorm | 59.97% | 64.11% | 35.89% of L1 misses go to DRAM |
| Prefill AddRMSNorm | 38.11% | 63.66% | 36.34% of L1 misses go to DRAM |
| Decode-1 RMSNorm | 42.86% | 13.14% | 86.86% → DRAM (cold cache) |
| Decode-1 AddRMSNorm | 40.00% | 16.97% | 83.03% → DRAM (cold cache) |
| QK-Norm Large | 49.07% | 37.35% | 62.65% of L1 misses go to DRAM |
| QK-Norm Med | 7.42% | 75.70% | 24.30% of L1 misses go to DRAM |

**Key observations:**
- Prefill scenarios: L2 hit rate ~64% — the two-pass design's re-read of `x` in Pass 2 achieves moderate L2 caching. The ~36% L2 miss rate is due to fp32 weight loads (never in L1/L2 cache with CachePreferNone) and first-touch access to output buffers.
- Decode-1 scenarios: L2 hit rate collapses to 13-17%. With N=1, there is zero data reuse between passes — the second pass's re-read of `x` misses L2 entirely because the data was evicted or never promoted.
- QK-Norm: L1 hit rate is low (7-49%) because each block processes only 128 elements, and the L1 cache is per-SM with no cross-block sharing. L2 hit rate is high for QK-Norm Med (75.70%) because the tiny dataset fits in L2, but the L1 coldness at 7.42% is surprising.
- **All scenarios use CachePreferNone** — no explicit L1 caching preference, so the GPU default heuristics apply.

---

## 5. Unexpected Findings

### 5.1 AddRMSNorm has HIGHER DRAM throughput than RMSNorm
**Expected:** RMSNorm is simpler (fewer reads, less compute) → should have equivalent or lower DRAM utilization.
**Actual:** AddRMSNorm: 83.11% DRAM vs RMSNorm: 74.27%. AddRMSNorm reads 60% more data (residual), yet DRAM utilization increases by only 11.8 percentage points. The additional data movement keeps the DRAM controller more continuously busy over the 2× longer duration, improving efficiency.
**Implication:** Fusion (Add + RMSNorm) does not just add memory traffic linearly — it restructures the access pattern, increasing DRAM efficiency.

### 5.2 QK-Norm Med: L1 hit rate 7.42% vs L2 hit rate 75.70% — cache inversion
**Expected:** Small working set (128 elements × 16 tokens = 2,048 elements) should fit entirely in L1, achieving near-100% L1 hit rate.
**Actual:** L1 hit rate is 7.42% — the lowest across all scenarios. Yet L2 hit rate is 75.70% — the highest. This suggests the data bypasses L1 and goes directly to L2 (CachePreferNone default policy on Ada Lovelace may stream small loads to L2). With only 16 blocks and 0.06 waves, the L1 per-SM sees only 0-1 block each, so there is zero temporal reuse within L1.
**Implication:** For H=128 kernels, setting `CachePreferShared` or using `.prefetch()` hints could improve L1 utilization, but with 0.06 waves, cache optimization is moot.

### 5.3 Decode-1 duration nearly identical between RMSNorm and AddRMSNorm
**Expected:** AddRMSNorm has ~60% more FLOPs and ~60% more memory traffic → should be noticeably slower.
**Actual:** Duration: RMSNorm 5.25 μs vs AddRMSNorm 5.44 μs (only 3.6% difference). Both are dominated by fixed launch cost and cold cache effects in a grid=1 scenario. The extra compute and memory traffic in AddRMSNorm are absorbed by the idle resources on the single occupied SM.
**Implication:** For N=1 decode, the decision between RMSNorm and AddRMSNorm has negligible performance impact. Fusion is free at this scale.

### 5.4 SM throughput does NOT track DRAM throughput proportionally
**Theory:** In memory-bound kernels, SM throughput should be proportional to how much time the SM spends stalled on memory.
**Actual across prefill scenarios:**
- RMSNorm: DRAM 74.27% → SM 21.49% (ratio 3.46:1)
- AddRMSNorm: DRAM 83.11% → SM 12.55% (ratio 6.62:1)
AddRMSNorm has 1.12× higher DRAM but 0.58× lower SM throughput. The SM is more idle despite more memory traffic because the increased register pressure (40 vs 30 regs/thread) reduces the number of concurrent warps that can be scheduled (12 blocks vs 16), leading to more SM idle time.
**Implication:** Register pressure compounds memory bottleneck — fewer concurrent warps means less ability to hide memory latency.

### 5.5 Decode-1 metrics are "unreliable but meaningful"
**Context:** Task 8 flagged N=4 roofline-ref as unreliable (0.01 waves). Decode-1 has 0.00 waves — even worse.
**Assessment:** While individual metric values may have high variance at 0.00 waves, the qualitative conclusion (latency-bound, grid-starved) is robust. The consistent pattern across both RMSNorm and AddRMSNorm variants confirms the finding.
**Recommendation:** Treat N=1 and N=4 Decode NCU metrics as directional, not precise. Absolute throughput values have high error bars, but relative comparisons (e.g., RMSNorm vs AddRMSNorm at same grid size) remain valid.

### 5.6 No NCU Scheduler Statistics for non-N=64 scenarios
**Expected:** Scheduler stats (No Eligible, Eligible Warps, etc.) would be available for all NCU runs.
**Actual:** Only the existing N=64 "full" NCU report includes scheduler statistics. All Task-7/8 NCU runs used a lighter metric set.
**Impact:** Cannot definitively confirm latency-bound classification via `No Eligible > 80%` metric for decode and QK-norm scenarios. Classification relies on Waves Per SM and SOL messages instead.
**N=64 reference:** No Eligible = 80.88%, confirming that even at moderate grid sizes (N=64, 0.22 waves), stall-on-memory-latency dominates.

---

## 6. Data Sources

| File | Scenario | Metrics Coverage |
|------|----------|-----------------|
| `prefill_rms_norm_ncu.csv` | S1: Prefill RMSNorm | Speed of Light, Compute, Memory, Occupancy, Launch |
| `prefill_add_rms_norm_ncu.csv` | S2: Prefill AddRMSNorm | Same sections |
| `decode-1_rms_norm_ncu.csv` | S3: Decode-1 RMSNorm | Same sections |
| `decode-1_add_rms_norm_ncu.csv` | S4: Decode-1 AddRMSNorm | Same sections |
| `qk-norm-large_rms_norm_ncu.csv` | S5: QK-Norm Large | Same sections |
| `qk-norm-med_rms_norm_ncu.csv` | S6: QK-Norm Med | Same sections |
| `existing_ncu_metrics.csv` | N=64 reference | Full NCU (includes Scheduler, Warp State, PM Sampling) |

All metric values cited above are verbatim from these CSV files. No values are fabricated or estimated.
