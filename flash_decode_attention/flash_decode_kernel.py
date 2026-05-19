import math
import torch
import triton
import triton.language as tl


@triton.jit
def flash_decode_kernel(
    q_ptr,                     # (batch_size, num_kv_heads, head_dim) fp16/bf16
    k_cache_ptr,               # layout depends on PAGED and USE_DEQUANT
    v_cache_ptr,
    k_scale_ptr,               # FP32 (num_blocks, block_size, num_kv_heads) — only when USE_DEQUANT
    v_scale_ptr,
    block_tables_ptr,          # int32 (batch_size, max_blocks) — only when PAGED
    context_lens_ptr,          # int32 (batch_size,)
    out_ptr,                   # (batch_size, 1, num_kv_heads, head_dim)
    softmax_scale,
    batch_size: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    block_size: tl.constexpr,
    block_shift: tl.constexpr,
    block_mask: tl.constexpr,
    max_blocks: tl.constexpr,
    max_context_len: tl.constexpr,
    context_len_stride: tl.constexpr,  # stride for contiguous cache: H * D
    PAGED: tl.constexpr,
    USE_DEQUANT: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
):
    idx = tl.program_id(0)
    seq_idx = idx // num_kv_heads
    head_idx = idx % num_kv_heads

    if seq_idx >= batch_size:
        return

    ctx_len = tl.load(context_lens_ptr + seq_idx)
    if ctx_len == 0:
        return

    # Load query vector, split into two halves for register management
    q_base = seq_idx * (num_kv_heads * head_dim) + head_idx * head_dim
    q1 = tl.load(q_ptr + q_base + tl.arange(0, half_dim)).to(tl.float32)
    q2 = tl.load(q_ptr + q_base + half_dim + tl.arange(0, half_dim)).to(tl.float32)

    # Precompute stride constants
    kv_cache_stride = block_size * num_kv_heads * head_dim
    kv_scale_stride = block_size * num_kv_heads

    # Initialize single-pass online softmax state
    # Use -1e30 (not -inf) to avoid NaN in exp(m - m_new) when m is still -inf
    m = tl.full([], -1e30, dtype=tl.float32)
    l = tl.full([], 0.0, dtype=tl.float32)
    o1 = tl.zeros([half_dim], dtype=tl.float32)
    o2 = tl.zeros([half_dim], dtype=tl.float32)

    # ================================================================
    # Single-pass: compute score, update softmax, accumulate V
    # ================================================================
    for pos in range(max_context_len):
        valid = pos < ctx_len

        # --- Compute K address ---
        if PAGED:
            block_i = pos >> block_shift
            local_pos = pos & block_mask
            physical_block = tl.load(block_tables_ptr + seq_idx * max_blocks + block_i)
            valid_block = (physical_block >= 0) & valid

            k_off = tl.where(valid_block,
                             physical_block * kv_cache_stride + local_pos * (num_kv_heads * head_dim) + head_idx * head_dim,
                             0)
            v_off = k_off  # same addressing for V

            if USE_DEQUANT:
                ks_off = tl.where(valid_block,
                                  physical_block * kv_scale_stride + local_pos * num_kv_heads + head_idx,
                                  0)
                k_s = tl.load(k_scale_ptr + ks_off)
                k_s = tl.where(valid_block, k_s, 0.0)
                vs_off = ks_off
                v_s = tl.load(v_scale_ptr + vs_off)
                v_s = tl.where(valid_block, v_s, 0.0)
        else:
            # Contiguous: (B, S, H, D)
            k_off = seq_idx * context_len_stride + pos * (num_kv_heads * head_dim) + head_idx * head_dim
            v_off = k_off
            valid_block = valid

        # --- Load K and compute score ---
        if USE_DEQUANT:
            k1 = tl.load(k_cache_ptr + k_off + tl.arange(0, half_dim)).to(tl.float32) * k_s
            k2 = tl.load(k_cache_ptr + k_off + half_dim + tl.arange(0, half_dim)).to(tl.float32) * k_s
        else:
            k1 = tl.load(k_cache_ptr + k_off + tl.arange(0, half_dim)).to(tl.float32)
            k2 = tl.load(k_cache_ptr + k_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        raw_score = (tl.sum(q1 * k1, axis=0) + tl.sum(q2 * k2, axis=0)) * softmax_scale
        score = tl.where(valid, raw_score, -1e30)

        # --- Online softmax update ---
        m_new = tl.maximum(m, score)
        correction = tl.exp(m - m_new)
        o1 = o1 * correction
        o2 = o2 * correction
        l = l * correction

        alpha = tl.exp(score - m_new)
        l = l + alpha

        # --- Load V and accumulate ---
        if USE_DEQUANT:
            v1 = tl.load(v_cache_ptr + v_off + tl.arange(0, half_dim)).to(tl.float32) * v_s
            v2 = tl.load(v_cache_ptr + v_off + half_dim + tl.arange(0, half_dim)).to(tl.float32) * v_s
        else:
            v1 = tl.load(v_cache_ptr + v_off + tl.arange(0, half_dim)).to(tl.float32)
            v2 = tl.load(v_cache_ptr + v_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        o1 = o1 + alpha * v1
        o2 = o2 + alpha * v2

        m = m_new

    # Final normalization
    o1 = o1 / l
    o2 = o2 / l

    # Write output
    out_base = seq_idx * (num_kv_heads * head_dim) + head_idx * head_dim
    if OUTPUT_DTYPE == 0:
        tl.store(out_ptr + out_base + tl.arange(0, half_dim), o1.to(tl.float16))
        tl.store(out_ptr + out_base + half_dim + tl.arange(0, half_dim), o2.to(tl.float16))
    elif OUTPUT_DTYPE == 1:
        tl.store(out_ptr + out_base + tl.arange(0, half_dim), o1.to(tl.bfloat16))
        tl.store(out_ptr + out_base + half_dim + tl.arange(0, half_dim), o2.to(tl.bfloat16))
    else:
        tl.store(out_ptr + out_base + tl.arange(0, half_dim), o1)
        tl.store(out_ptr + out_base + half_dim + tl.arange(0, half_dim), o2)


@triton.jit
def flash_decode_kernel_fp8_e4m3(
    q_ptr,                     # (batch_size, num_kv_heads, head_dim) fp16/bf16
    k_cache_ptr,               # FP8_E4M3, layout depends on PAGED
    v_cache_ptr,
    k_scale_ptr,               # FP32 (num_blocks, block_size, num_kv_heads)
    v_scale_ptr,
    block_tables_ptr,          # int32 (batch_size, max_blocks)
    context_lens_ptr,          # int32 (batch_size,)
    out_ptr,                   # (batch_size, 1, num_kv_heads, head_dim)
    softmax_scale,
    batch_size: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    block_size: tl.constexpr,
    block_shift: tl.constexpr,
    block_mask: tl.constexpr,
    max_blocks: tl.constexpr,
    max_context_len: tl.constexpr,
    context_len_stride: tl.constexpr,
    PAGED: tl.constexpr,
    USE_DEQUANT: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
):
    idx = tl.program_id(0)
    seq_idx = idx // num_kv_heads
    head_idx = idx % num_kv_heads

    if seq_idx >= batch_size:
        return

    ctx_len = tl.load(context_lens_ptr + seq_idx)
    if ctx_len == 0:
        return

    q_base = seq_idx * (num_kv_heads * head_dim) + head_idx * head_dim
    q1 = tl.load(q_ptr + q_base + tl.arange(0, half_dim)).to(tl.float32)
    q2 = tl.load(q_ptr + q_base + half_dim + tl.arange(0, half_dim)).to(tl.float32)

    kv_cache_stride = block_size * num_kv_heads * head_dim
    kv_scale_stride = block_size * num_kv_heads

    m = tl.full([], -1e30, dtype=tl.float32)
    l = tl.full([], 0.0, dtype=tl.float32)
    o1 = tl.zeros([half_dim], dtype=tl.float32)
    o2 = tl.zeros([half_dim], dtype=tl.float32)

    for pos in range(max_context_len):
        valid = pos < ctx_len

        if PAGED:
            block_i = pos >> block_shift
            local_pos = pos & block_mask
            physical_block = tl.load(block_tables_ptr + seq_idx * max_blocks + block_i)
            valid_block = (physical_block >= 0) & valid

            k_off = tl.where(valid_block,
                             physical_block * kv_cache_stride + local_pos * (num_kv_heads * head_dim) + head_idx * head_dim,
                             0)
            v_off = k_off

            if USE_DEQUANT:
                ks_off = tl.where(valid_block,
                                  physical_block * kv_scale_stride + local_pos * num_kv_heads + head_idx,
                                  0)
                k_s = tl.load(k_scale_ptr + ks_off)
                k_s = tl.where(valid_block, k_s, 0.0)
                vs_off = ks_off
                v_s = tl.load(v_scale_ptr + vs_off)
                v_s = tl.where(valid_block, v_s, 0.0)
        else:
            k_off = seq_idx * context_len_stride + pos * (num_kv_heads * head_dim) + head_idx * head_dim
            v_off = k_off
            valid_block = valid

        if USE_DEQUANT:
            k1 = tl.load(k_cache_ptr + k_off + tl.arange(0, half_dim)).to(tl.float32) * k_s
            k2 = tl.load(k_cache_ptr + k_off + half_dim + tl.arange(0, half_dim)).to(tl.float32) * k_s
        else:
            k1 = tl.load(k_cache_ptr + k_off + tl.arange(0, half_dim)).to(tl.float32)
            k2 = tl.load(k_cache_ptr + k_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        raw_score = (tl.sum(q1 * k1, axis=0) + tl.sum(q2 * k2, axis=0)) * softmax_scale
        score = tl.where(valid, raw_score, -1e30)

        m_new = tl.maximum(m, score)
        correction = tl.exp(m - m_new)
        o1 = o1 * correction
        o2 = o2 * correction
        l = l * correction

        alpha = tl.exp(score - m_new)
        l = l + alpha

        if USE_DEQUANT:
            v1 = tl.load(v_cache_ptr + v_off + tl.arange(0, half_dim)).to(tl.float32) * v_s
            v2 = tl.load(v_cache_ptr + v_off + half_dim + tl.arange(0, half_dim)).to(tl.float32) * v_s
        else:
            v1 = tl.load(v_cache_ptr + v_off + tl.arange(0, half_dim)).to(tl.float32)
            v2 = tl.load(v_cache_ptr + v_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        o1 = o1 + alpha * v1
        o2 = o2 + alpha * v2

        m = m_new

    o1 = o1 / l
    o2 = o2 / l

    out_base = seq_idx * (num_kv_heads * head_dim) + head_idx * head_dim
    if OUTPUT_DTYPE == 0:
        tl.store(out_ptr + out_base + tl.arange(0, half_dim), o1.to(tl.float16))
        tl.store(out_ptr + out_base + half_dim + tl.arange(0, half_dim), o2.to(tl.float16))
    elif OUTPUT_DTYPE == 1:
        tl.store(out_ptr + out_base + tl.arange(0, half_dim), o1.to(tl.bfloat16))
        tl.store(out_ptr + out_base + half_dim + tl.arange(0, half_dim), o2.to(tl.bfloat16))
    else:
        tl.store(out_ptr + out_base + tl.arange(0, half_dim), o1)
        tl.store(out_ptr + out_base + half_dim + tl.arange(0, half_dim), o2)


@triton.jit
def flash_decode_kernel_fp8_e5m2(
    q_ptr,                     # (batch_size, num_kv_heads, head_dim) fp16/bf16
    k_cache_ptr,               # FP8_E5M2, layout depends on PAGED
    v_cache_ptr,
    k_scale_ptr,               # FP32 (num_blocks, block_size, num_kv_heads)
    v_scale_ptr,
    block_tables_ptr,          # int32 (batch_size, max_blocks)
    context_lens_ptr,          # int32 (batch_size,)
    out_ptr,                   # (batch_size, 1, num_kv_heads, head_dim)
    softmax_scale,
    batch_size: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    block_size: tl.constexpr,
    block_shift: tl.constexpr,
    block_mask: tl.constexpr,
    max_blocks: tl.constexpr,
    max_context_len: tl.constexpr,
    context_len_stride: tl.constexpr,
    PAGED: tl.constexpr,
    USE_DEQUANT: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
):
    idx = tl.program_id(0)
    seq_idx = idx // num_kv_heads
    head_idx = idx % num_kv_heads

    if seq_idx >= batch_size:
        return

    ctx_len = tl.load(context_lens_ptr + seq_idx)
    if ctx_len == 0:
        return

    q_base = seq_idx * (num_kv_heads * head_dim) + head_idx * head_dim
    q1 = tl.load(q_ptr + q_base + tl.arange(0, half_dim)).to(tl.float32)
    q2 = tl.load(q_ptr + q_base + half_dim + tl.arange(0, half_dim)).to(tl.float32)

    kv_cache_stride = block_size * num_kv_heads * head_dim
    kv_scale_stride = block_size * num_kv_heads

    m = tl.full([], -1e30, dtype=tl.float32)
    l = tl.full([], 0.0, dtype=tl.float32)
    o1 = tl.zeros([half_dim], dtype=tl.float32)
    o2 = tl.zeros([half_dim], dtype=tl.float32)

    for pos in range(max_context_len):
        valid = pos < ctx_len

        if PAGED:
            block_i = pos >> block_shift
            local_pos = pos & block_mask
            physical_block = tl.load(block_tables_ptr + seq_idx * max_blocks + block_i)
            valid_block = (physical_block >= 0) & valid

            k_off = tl.where(valid_block,
                             physical_block * kv_cache_stride + local_pos * (num_kv_heads * head_dim) + head_idx * head_dim,
                             0)
            v_off = k_off

            if USE_DEQUANT:
                ks_off = tl.where(valid_block,
                                  physical_block * kv_scale_stride + local_pos * num_kv_heads + head_idx,
                                  0)
                k_s = tl.load(k_scale_ptr + ks_off)
                k_s = tl.where(valid_block, k_s, 0.0)
                vs_off = ks_off
                v_s = tl.load(v_scale_ptr + vs_off)
                v_s = tl.where(valid_block, v_s, 0.0)
        else:
            k_off = seq_idx * context_len_stride + pos * (num_kv_heads * head_dim) + head_idx * head_dim
            v_off = k_off
            valid_block = valid

        if USE_DEQUANT:
            k1 = tl.load(k_cache_ptr + k_off + tl.arange(0, half_dim)).to(tl.float32) * k_s
            k2 = tl.load(k_cache_ptr + k_off + half_dim + tl.arange(0, half_dim)).to(tl.float32) * k_s
        else:
            k1 = tl.load(k_cache_ptr + k_off + tl.arange(0, half_dim)).to(tl.float32)
            k2 = tl.load(k_cache_ptr + k_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        raw_score = (tl.sum(q1 * k1, axis=0) + tl.sum(q2 * k2, axis=0)) * softmax_scale
        score = tl.where(valid, raw_score, -1e30)

        m_new = tl.maximum(m, score)
        correction = tl.exp(m - m_new)
        o1 = o1 * correction
        o2 = o2 * correction
        l = l * correction

        alpha = tl.exp(score - m_new)
        l = l + alpha

        if USE_DEQUANT:
            v1 = tl.load(v_cache_ptr + v_off + tl.arange(0, half_dim)).to(tl.float32) * v_s
            v2 = tl.load(v_cache_ptr + v_off + half_dim + tl.arange(0, half_dim)).to(tl.float32) * v_s
        else:
            v1 = tl.load(v_cache_ptr + v_off + tl.arange(0, half_dim)).to(tl.float32)
            v2 = tl.load(v_cache_ptr + v_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        o1 = o1 + alpha * v1
        o2 = o2 + alpha * v2

        m = m_new

    o1 = o1 / l
    o2 = o2 / l

    out_base = seq_idx * (num_kv_heads * head_dim) + head_idx * head_dim
    if OUTPUT_DTYPE == 0:
        tl.store(out_ptr + out_base + tl.arange(0, half_dim), o1.to(tl.float16))
        tl.store(out_ptr + out_base + half_dim + tl.arange(0, half_dim), o2.to(tl.float16))
    elif OUTPUT_DTYPE == 1:
        tl.store(out_ptr + out_base + tl.arange(0, half_dim), o1.to(tl.bfloat16))
        tl.store(out_ptr + out_base + half_dim + tl.arange(0, half_dim), o2.to(tl.bfloat16))
    else:
        tl.store(out_ptr + out_base + tl.arange(0, half_dim), o1)
        tl.store(out_ptr + out_base + half_dim + tl.arange(0, half_dim), o2)


def flash_decode_attention(
    q: torch.Tensor,              # (batch_size, num_kv_heads, head_dim) bf16/fp16
    k_cache: torch.Tensor,        # layout depends on paged/dequant mode
    v_cache: torch.Tensor,
    k_scale: torch.Tensor = None, # FP32, required for fused dequant
    v_scale: torch.Tensor = None,
    block_tables: torch.Tensor = None,  # int32 (batch_size, max_blocks)
    context_lens: torch.Tensor = None,  # int32 (batch_size,)
    softmax_scale: float = None,
    block_size: int = 256,
) -> torch.Tensor:
    batch_size, num_kv_heads, head_dim = q.shape

    assert head_dim == triton.next_power_of_2(head_dim), \
        f"head_dim must be power of 2, got {head_dim}"

    PAGED = block_tables is not None
    USE_DEQUANT = k_scale is not None

    if PAGED:
        assert block_size > 0 and (block_size & (block_size - 1)) == 0, \
            f"block_size must be power of 2, got {block_size}"
        max_blocks = block_tables.shape[1]
        max_context_len = context_lens.max().item()
        block_shift = int(math.log2(block_size))
        block_mask = block_size - 1
        context_len_stride = 0  # unused in paged mode
    else:
        max_context_len = k_cache.shape[1]
        max_blocks = 1
        block_shift = 0
        block_mask = 0
        block_size = 1
        context_len_stride = max_context_len * num_kv_heads * head_dim

    if softmax_scale is None:
        softmax_scale = head_dim ** -0.5

    out = torch.zeros(batch_size, 1, num_kv_heads, head_dim,
                      dtype=q.dtype, device=q.device)

    if q.dtype == torch.float16:
        output_dtype = 0
    elif q.dtype == torch.bfloat16:
        output_dtype = 1
    else:
        output_dtype = 2

    # Dummy tensors for unused pointers
    if k_scale is None:
        k_scale = torch.empty(1, device=q.device)
    if v_scale is None:
        v_scale = torch.empty(1, device=q.device)
    if block_tables is None:
        block_tables = torch.empty(1, device=q.device, dtype=torch.int32)

    grid = (batch_size * num_kv_heads,)

    # Select kernel based on cache dtype
    if k_cache.dtype == torch.float8_e4m3fn:
        kernel = flash_decode_kernel_fp8_e4m3
    elif k_cache.dtype == torch.float8_e5m2:
        kernel = flash_decode_kernel_fp8_e5m2
    else:
        kernel = flash_decode_kernel

    kernel[grid](
        q, k_cache, v_cache, k_scale, v_scale,
        block_tables, context_lens, out,
        softmax_scale=softmax_scale,
        batch_size=batch_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        half_dim=head_dim // 2,
        block_size=block_size,
        block_shift=block_shift,
        block_mask=block_mask,
        max_blocks=max_blocks,
        max_context_len=max_context_len,
        context_len_stride=context_len_stride,
        PAGED=PAGED,
        USE_DEQUANT=USE_DEQUANT,
        OUTPUT_DTYPE=output_dtype,
    )

    return out
