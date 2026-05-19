# AGENTS.md

## Environment

- **venv**: `source /home/u22/ai_projects/.venv/bin/activate`
- **Install**: `uv add .` (requires torch, triton, flash-attn, transformers, xxhash, numpy)
- **Model**: `/home/u22/ai_projects/Qwen3-0.6B/` — hardcoded in all tests, benchmarks, and `example.py`
- Python 3.10–3.12, no CI/lint/typecheck configured

## Running Tests

No pytest. All tests are standalone scripts. Need GPU + model file.

```bash
# Main benchmarks
python tests/benchmark.py --scenario single_batch     # also: multi_batch, mixed_length, stress
python tests/test_memory.py                            # kv_quant memory comparison across formats
python tests/test_memory_pressure.py                   # preemption stress under memory pressure
python tests/test_decoder_analysis.py                  # decode-phase timing with/without quantization

# Suite runners
python tests/test_continuous_batching/run_all.py
python tests/test_kv_quant/run_all.py

# Experimental fused kernel tests
python fused_qkv_norm_rope/test_fused.py
python fused_rms_norm/test_fused.py
python fused_dequant_attention/test_fused.py
python flash_decode_attention/test_flash_decode.py

# Quick smoke test
bash run_test.sh                                       # hardcoded model path
```

## Architecture (layered, ~1,500+ core lines)

```
User API:  LLM(llm.py) — subclass of LLMEngine, only public export
Engine:    LLMEngine(engine/llm_engine.py)
             ├── Scheduler(engine/scheduler.py)       — chunked prefill + two-phase scheduling
             ├── BlockManager(engine/block_manager.py) — paged KV cache, xxhash prefix caching
             └── ModelRunner(engine/model_runner.py)  — GPU execution, CUDA graphs, NCCL TP IPC
Model:     Qwen3ForCausalLM(models/qwen3.py)          — Qwen3 only, fused QKV + gate/up proj
Layers:    layers/attention.py, kv_quant.py, linear.py, layernorm.py, rotary_embedding.py,
           sampler.py, activation.py, embed_head.py
Utils:     utils/context.py (global Context singleton), utils/loader.py (SafeTensors loader)
```

## Key Design Details

- **Chunked Prefill**: `Scheduler.schedule()` dispatches partial prompts via `num_scheduled_tokens`. `postprocess(seqs, token_ids, is_prefill)` takes 3 args.
- **Continuous Batching**: `LLMEngine.generate()` has `batch_size` param — adds requests incrementally, not all-at-once.
- **KV Cache Quantization**: `config.kv_quant=True` or `"int8"`/`"fp8_e4m3"`/`"fp8_e5m2"`. Triton INT8/FP8 store+dequant kernels in `layers/kv_quant.py`. Attention layer uses lazy imports for kv_quant module.
- **Global Context**: `set_context()` before model forward, `get_context()` reads in layers, `reset_context()` after. Avoids threading state through every layer call. Fields: `is_prefill`, `cu_seqlens_q/k`, `max_seqlen_q/k`, `slot_mapping`, `context_lens`, `block_tables`.
- **Weight Packing**: `packed_modules_mapping` maps HF names `q_proj`/`k_proj`/`v_proj` → `qkv_proj`, `gate_proj`/`up_proj` → `gate_up_proj`. Weight loader uses this for TP-sharded SafeTensors loading.
- **CUDA Graphs**: Decode only (fixed grid). Prefill runs eager (variable shapes). Captured batch sizes: 1,2,4,8,16...512.
- **torch.compile**: Operator-level only — RMSNorm, RoPE, Sampler, SiluAndMul. Not the full model.
- **TP IPC**: `SharedMemory` + pickle + `multiprocessing.Event` for control messages. NCCL for data (all_reduce, gather).
- **Sequence Serialization**: `__getstate__`/`__setstate__` sends full `token_ids` during prefill, only `last_token` during decode.

## Experimental Directories (standalone, not integrated)

| Directory | Description |
|-----------|-------------|
| `fused_rms_norm/` | Fused RMSNorm with residual add |
| `fused_qkv_norm_rope/` | Fused QKV split + RMSNorm + RoPE |
| `fused_dequant_attention/` | Fused dequant + paged attention |
| `flash_decode_attention/` | Custom flash decode attention (FP16/FP8) |
