# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Nano-vLLM is a minimal (~1,200 lines) reimplementation of vLLM's core LLM inference engine in Python. It supports continuous batching, paged attention with prefix caching, tensor parallelism (1-8 GPUs), CUDA graphs, torch.compile, and INT8/FP8 KV cache quantization. Currently only the Qwen3 model architecture is implemented.

## Environment Setup

This project uses a `uv`-managed virtual environment. Before any commands, activate it:

```bash
source /home/u22/ai_projects/.venv/bin/activate
```


## Build & Install

```bash
pip install -e .                    # editable install (requires torch, triton, flash-attn, transformers, xxhash)
```

Python 3.10–3.12 required. No CI, linting, or pre-commit hooks are configured.

## Running Tests & Benchmarks

There is no pytest or formal test runner. All tests are standalone scripts:

```bash
python tests/benchmark.py --scenario single_batch   # or: multi_batch, mixed_length, stress
python tests/test_decoder_analysis.py                # decode-phase timing with/without quantization
python tests/test_memory.py                          # GPU memory usage across quant formats
python fused_qkv_norm_rope/test_fused.py             # fused kernel correctness + perf benchmarks
bash run_test.sh                                     # quick throughput comparison (hardcoded model path)
```

## Architecture (layered, top-down)

```
User API:  LLM (llm.py) ── subclass of LLMEngine, only public export besides SamplingParams

Engine:    LLMEngine (engine/llm_engine.py)
           ├── Scheduler (engine/scheduler.py)     – prefill/decode two-phase scheduling, smart preemption
           ├── BlockManager (engine/block_manager.py) – paged KV cache with xxhash prefix caching
           └── ModelRunner (engine/model_runner.py) – GPU execution, CUDA graphs, NCCL TP IPC via SharedMemory

Model:     Qwen3ForCausalLM (models/qwen3.py) – fused QKV + gate/up projections, q_norm/k_norm before RoPE

Layers:    layers/
           ├── attention.py      – FlashAttention (varlen prefill, paged decode), Triton KV cache store kernel
           ├── linear.py         – TP-sharded linear layers (Column/Row/QKV/Merged parallel)
           ├── kv_quant.py       – Triton INT8/FP8 quantize/dequantize kernels
           ├── layernorm.py      – RMSNorm with fused residual add path (@torch.compile)
           ├── rotary_embedding.py – RoPE with cached cos/sin (@torch.compile)
           ├── sampler.py        – Gumbel-max sampling (@torch.compile)
           ├── activation.py     – SiluAndMul/SwiGLU (@torch.compile)
           └── embed_head.py     – Vocab-parallel embedding + LM head with TP gather

Utils:     utils/context.py – global Context singleton for attention metadata
           utils/loader.py  – SafeTensors weight loader with TP shard mapping
```

## Key Design Decisions

- **Global context singleton** (`nanovllm/utils/context.py`): Attention metadata (cu_seqlens, slot_mapping, block_tables) is set on a module-level `Context` dataclass before each model forward pass and read by layers during execution. This avoids threading state through every layer call.
- **Packed module mapping**: HF weight names (q/k/v_proj) are fused into single parameters (qkv_proj) via `packed_modules_mapping` dicts on the model class. The weight loader uses these to shard and load SafeTensors checkpoints.
- **CUDA graphs**: Captured only for decode phase (fixed grid size). Prefill always runs eagerly due to variable sequence lengths.
- **torch.compile**: Applied to hot-path operators (RMSNorm, RoPE, Sampler, SiluAndMul) rather than the full model, to avoid graph breaks from dynamic shapes and control flow.
- **TP IPC**: Tensor parallelism uses `SharedMemory` + pickle + `multiprocessing.Event` for CPU-side coordination, and NCCL for GPU collective ops.
- **Sequence serialization**: `Sequence.__getstate__`/`__setstate__` optimizes IPC by transmitting only `last_token` during decode instead of the full token list.

## Config Defaults (nanovllm/config.py)

`max_num_batched_tokens=16384`, `max_num_seqs=512`, `max_model_len=4096`, `gpu_memory_utilization=0.9`, `kvcache_block_size=256`. KV cache quantization is off by default; set `kv_quant=True` (or "int8"/"fp8_e4m3"/"fp8_e5m2") to enable.

## Experimental: fused_qkv_norm_rope/

Standalone Triton kernel that fuses QKV split + RMSNorm + RoPE into a single kernel pass. Not integrated into the main package. Run `python fused_qkv_norm_rope/test_fused.py` for correctness and benchmarks.
