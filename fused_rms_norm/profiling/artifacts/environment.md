# Environment Verification — RMSNorm Profiling

## GPU Info
| Property | Value |
|----------|-------|
| Name | NVIDIA GeForce RTX 4060 Laptop GPU |
| VRAM | 8188 MiB (~8 GB) |
| Compute Capability | 8.9 |

## Software Versions
| Component | Version |
|-----------|---------|
| Triton | 3.6.0 |
| PyTorch | 2.11.0+cu130 |
| CUDA | 13.0 (inferred from PyTorch version) |
| Python | 3.10 (from venv) |

## Correctness Baseline
- **Result: 168/168 passed** ✓
- All hidden sizes (64–4096), batch sizes (N=1–256), dtypes (bf16/fp16/fp32)
- Both `rms_norm` and `add_rms_norm` variants
- Full benchmark + memory bandwidth analysis completed successfully
- Report saved to `fused_rms_norm/report.md`

## VRAM Assessment
- Total available: **8188 MiB**
- Required for N=256 scenarios: **well within limits**
  - N=256 × hidden=4096 × bf16 (2 bytes) = ~2 MB input
  - Weight (fp32): 16 KB
  - Intermediate buffers: negligible for a single kernel
- **Pass: VRAM ≥ 8 GB confirmed** ✓

## Known Issues
- `fused_rms_norm/profile.py` shadows stdlib `profile` module when running from the package directory. Must rename to `profile_script.py` (or run with modified `sys.path`) to avoid `AttributeError: module 'profile' has no attribute 'run'` when `torch.compile` triggers `cProfile` import. This was worked around during pre-check.
