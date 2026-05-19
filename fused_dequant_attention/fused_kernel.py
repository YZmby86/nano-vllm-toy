import math
import torch
import triton
import triton.language as tl


@triton.jit
def fused_dequant_attention_int8_kernel(
    q_ptr,                 # (batch_size, num_kv_heads, head_dim)
    k_cache_ptr,           # INT8 (num_blocks, block_size, num_kv_heads * head_dim)
    v_cache_ptr,           # INT8
    k_scale_ptr,           # FP32 (num_blocks, block_size, num_kv_heads)
    v_scale_ptr,           # FP32
    block_tables_ptr,      # int32 (batch_size, max_blocks)
    context_lens_ptr,      # int32 (batch_size,)
    score_ptr,             # FP32 (batch_size, num_kv_heads, max_context_len)
    out_ptr,               # (batch_size, 1, num_kv_heads, head_dim)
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

    # Load query vector
    q_base = seq_idx * (num_kv_heads * head_dim) + head_idx * head_dim
    q1 = tl.load(q_ptr + q_base + tl.arange(0, half_dim)).to(tl.float32)
    q2 = tl.load(q_ptr + q_base + half_dim + tl.arange(0, half_dim)).to(tl.float32)

    # Precompute stride constants
    k_cache_stride = block_size * num_kv_heads * head_dim
    k_scale_stride = block_size * num_kv_heads

    # ================================================================
    # Pass 1: compute scores + online softmax statistics
    # ================================================================
    m = -float("inf")
    l = 0.0

    for pos in range(max_context_len):
        valid = pos < ctx_len

        block_i = pos >> block_shift
        local_pos = pos & block_mask
        physical_block = tl.load(block_tables_ptr + seq_idx * max_blocks + block_i)
        valid_block = (physical_block >= 0) & valid

        # Load K and dequantize
        k_off = tl.where(valid_block,
                         physical_block * k_cache_stride + local_pos * (num_kv_heads * head_dim) + head_idx * head_dim,
                         0)
        k1 = tl.load(k_cache_ptr + k_off + tl.arange(0, half_dim)).to(tl.float32)
        k2 = tl.load(k_cache_ptr + k_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        ks_off = tl.where(valid_block,
                          physical_block * k_scale_stride + local_pos * num_kv_heads + head_idx,
                          0)
        k_s = tl.load(k_scale_ptr + ks_off)
        k_s = tl.where(valid_block, k_s, 0.0)
        k1 = k1 * k_s
        k2 = k2 * k_s

        # QK dot product
        raw_score = (tl.sum(q1 * k1, axis=0) + tl.sum(q2 * k2, axis=0)) * softmax_scale
        score = tl.where(valid, raw_score, -1e30)

        # Online softmax update
        m_new = tl.maximum(m, score)
        alpha = tl.exp(m - m_new)
        l_new = l * alpha + tl.exp(score - m_new)
        m = tl.where(valid, m_new, m)
        l = tl.where(valid, l_new, l)

        # Store score for pass 2
        score_off = seq_idx * (num_kv_heads * max_context_len) + head_idx * max_context_len + pos
        tl.store(score_ptr + score_off, score)

    # ================================================================
    # Pass 2: accumulate weighted V
    # ================================================================
    o1 = tl.zeros([half_dim], dtype=tl.float32)
    o2 = tl.zeros([half_dim], dtype=tl.float32)

    for pos in range(max_context_len):
        valid = pos < ctx_len

        # Load precomputed score
        score_off = seq_idx * (num_kv_heads * max_context_len) + head_idx * max_context_len + pos
        score = tl.load(score_ptr + score_off)
        p = tl.exp(score - m) / l
        p = tl.where(valid, p, 0.0)

        # Load V and dequantize
        block_i = pos >> block_shift
        local_pos = pos & block_mask
        physical_block = tl.load(block_tables_ptr + seq_idx * max_blocks + block_i)
        valid_block = (physical_block >= 0) & valid

        v_off = tl.where(valid_block,
                         physical_block * k_cache_stride + local_pos * (num_kv_heads * head_dim) + head_idx * head_dim,
                         0)
        v1 = tl.load(v_cache_ptr + v_off + tl.arange(0, half_dim)).to(tl.float32)
        v2 = tl.load(v_cache_ptr + v_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        vs_off = tl.where(valid_block,
                          physical_block * k_scale_stride + local_pos * num_kv_heads + head_idx,
                          0)
        v_s = tl.load(v_scale_ptr + vs_off)
        v_s = tl.where(valid_block, v_s, 0.0)
        v1 = v1 * v_s
        v2 = v2 * v_s

        o1 += p * v1
        o2 += p * v2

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
def fused_dequant_attention_fp8_e4m3_kernel(
    q_ptr,                 # (batch_size, num_kv_heads, head_dim)
    k_cache_ptr,           # FP8_E4M3 (num_blocks, block_size, num_kv_heads * head_dim)
    v_cache_ptr,           # FP8_E4M3
    k_scale_ptr,           # FP32 (num_blocks, block_size, num_kv_heads)
    v_scale_ptr,           # FP32
    block_tables_ptr,      # int32 (batch_size, max_blocks)
    context_lens_ptr,      # int32 (batch_size,)
    score_ptr,             # FP32 (batch_size, num_kv_heads, max_context_len)
    out_ptr,               # (batch_size, 1, num_kv_heads, head_dim)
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

    k_cache_stride = block_size * num_kv_heads * head_dim
    k_scale_stride = block_size * num_kv_heads

    m = -float("inf")
    l = 0.0

    for pos in range(max_context_len):
        valid = pos < ctx_len

        block_i = pos >> block_shift
        local_pos = pos & block_mask
        physical_block = tl.load(block_tables_ptr + seq_idx * max_blocks + block_i)
        valid_block = (physical_block >= 0) & valid

        k_off = tl.where(valid_block,
                         physical_block * k_cache_stride + local_pos * (num_kv_heads * head_dim) + head_idx * head_dim,
                         0)
        k1 = tl.load(k_cache_ptr + k_off + tl.arange(0, half_dim)).to(tl.float32)
        k2 = tl.load(k_cache_ptr + k_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        ks_off = tl.where(valid_block,
                          physical_block * k_scale_stride + local_pos * num_kv_heads + head_idx,
                          0)
        k_s = tl.load(k_scale_ptr + ks_off)
        k_s = tl.where(valid_block, k_s, 0.0)
        k1 = k1 * k_s
        k2 = k2 * k_s

        raw_score = (tl.sum(q1 * k1, axis=0) + tl.sum(q2 * k2, axis=0)) * softmax_scale
        score = tl.where(valid, raw_score, -1e30)

        m_new = tl.maximum(m, score)
        alpha = tl.exp(m - m_new)
        l_new = l * alpha + tl.exp(score - m_new)
        m = tl.where(valid, m_new, m)
        l = tl.where(valid, l_new, l)

        score_off = seq_idx * (num_kv_heads * max_context_len) + head_idx * max_context_len + pos
        tl.store(score_ptr + score_off, score)

    o1 = tl.zeros([half_dim], dtype=tl.float32)
    o2 = tl.zeros([half_dim], dtype=tl.float32)

    for pos in range(max_context_len):
        valid = pos < ctx_len

        score_off = seq_idx * (num_kv_heads * max_context_len) + head_idx * max_context_len + pos
        score = tl.load(score_ptr + score_off)
        p = tl.exp(score - m) / l
        p = tl.where(valid, p, 0.0)

        block_i = pos >> block_shift
        local_pos = pos & block_mask
        physical_block = tl.load(block_tables_ptr + seq_idx * max_blocks + block_i)
        valid_block = (physical_block >= 0) & valid

        v_off = tl.where(valid_block,
                         physical_block * k_cache_stride + local_pos * (num_kv_heads * head_dim) + head_idx * head_dim,
                         0)
        v1 = tl.load(v_cache_ptr + v_off + tl.arange(0, half_dim)).to(tl.float32)
        v2 = tl.load(v_cache_ptr + v_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        vs_off = tl.where(valid_block,
                          physical_block * k_scale_stride + local_pos * num_kv_heads + head_idx,
                          0)
        v_s = tl.load(v_scale_ptr + vs_off)
        v_s = tl.where(valid_block, v_s, 0.0)
        v1 = v1 * v_s
        v2 = v2 * v_s

        o1 += p * v1
        o2 += p * v2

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
def fused_dequant_attention_fp8_e5m2_kernel(
    q_ptr,                 # (batch_size, num_kv_heads, head_dim)
    k_cache_ptr,           # FP8_E5M2 (num_blocks, block_size, num_kv_heads * head_dim)
    v_cache_ptr,           # FP8_E5M2
    k_scale_ptr,           # FP32 (num_blocks, block_size, num_kv_heads)
    v_scale_ptr,           # FP32
    block_tables_ptr,      # int32 (batch_size, max_blocks)
    context_lens_ptr,      # int32 (batch_size,)
    score_ptr,             # FP32 (batch_size, num_kv_heads, max_context_len)
    out_ptr,               # (batch_size, 1, num_kv_heads, head_dim)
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

    k_cache_stride = block_size * num_kv_heads * head_dim
    k_scale_stride = block_size * num_kv_heads

    m = -float("inf")
    l = 0.0

    for pos in range(max_context_len):
        valid = pos < ctx_len

        block_i = pos >> block_shift
        local_pos = pos & block_mask
        physical_block = tl.load(block_tables_ptr + seq_idx * max_blocks + block_i)
        valid_block = (physical_block >= 0) & valid

        k_off = tl.where(valid_block,
                         physical_block * k_cache_stride + local_pos * (num_kv_heads * head_dim) + head_idx * head_dim,
                         0)
        k1 = tl.load(k_cache_ptr + k_off + tl.arange(0, half_dim)).to(tl.float32)
        k2 = tl.load(k_cache_ptr + k_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        ks_off = tl.where(valid_block,
                          physical_block * k_scale_stride + local_pos * num_kv_heads + head_idx,
                          0)
        k_s = tl.load(k_scale_ptr + ks_off)
        k_s = tl.where(valid_block, k_s, 0.0)
        k1 = k1 * k_s
        k2 = k2 * k_s

        raw_score = (tl.sum(q1 * k1, axis=0) + tl.sum(q2 * k2, axis=0)) * softmax_scale
        score = tl.where(valid, raw_score, -1e30)

        m_new = tl.maximum(m, score)
        alpha = tl.exp(m - m_new)
        l_new = l * alpha + tl.exp(score - m_new)
        m = tl.where(valid, m_new, m)
        l = tl.where(valid, l_new, l)

        score_off = seq_idx * (num_kv_heads * max_context_len) + head_idx * max_context_len + pos
        tl.store(score_ptr + score_off, score)

    o1 = tl.zeros([half_dim], dtype=tl.float32)
    o2 = tl.zeros([half_dim], dtype=tl.float32)

    for pos in range(max_context_len):
        valid = pos < ctx_len

        score_off = seq_idx * (num_kv_heads * max_context_len) + head_idx * max_context_len + pos
        score = tl.load(score_ptr + score_off)
        p = tl.exp(score - m) / l
        p = tl.where(valid, p, 0.0)

        block_i = pos >> block_shift
        local_pos = pos & block_mask
        physical_block = tl.load(block_tables_ptr + seq_idx * max_blocks + block_i)
        valid_block = (physical_block >= 0) & valid

        v_off = tl.where(valid_block,
                         physical_block * k_cache_stride + local_pos * (num_kv_heads * head_dim) + head_idx * head_dim,
                         0)
        v1 = tl.load(v_cache_ptr + v_off + tl.arange(0, half_dim)).to(tl.float32)
        v2 = tl.load(v_cache_ptr + v_off + half_dim + tl.arange(0, half_dim)).to(tl.float32)

        vs_off = tl.where(valid_block,
                          physical_block * k_scale_stride + local_pos * num_kv_heads + head_idx,
                          0)
        v_s = tl.load(v_scale_ptr + vs_off)
        v_s = tl.where(valid_block, v_s, 0.0)
        v1 = v1 * v_s
        v2 = v2 * v_s

        o1 += p * v1
        o2 += p * v2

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


def fused_dequant_attention(
    q: torch.Tensor,              # (batch_size, num_kv_heads, head_dim) bf16/fp16
    k_cache: torch.Tensor,        # INT8 (num_blocks, block_size, num_kv_heads * head_dim)
    v_cache: torch.Tensor,        # INT8
    k_scale: torch.Tensor,        # FP32 (num_blocks, block_size, num_kv_heads)
    v_scale: torch.Tensor,        # FP32
    block_tables: torch.Tensor,   # int32 (batch_size, max_blocks)
    context_lens: torch.Tensor,   # int32 (batch_size,)
    softmax_scale: float,
    block_size: int,
) -> torch.Tensor:
    batch_size, num_kv_heads, head_dim = q.shape
    max_blocks = block_tables.shape[1]
    max_context_len = context_lens.max().item()

    assert head_dim == triton.next_power_of_2(head_dim), f"head_dim must be power of 2, got {head_dim}"
    assert block_size > 0 and (block_size & (block_size - 1)) == 0, f"block_size must be power of 2, got {block_size}"

    block_shift = int(math.log2(block_size))
    block_mask = block_size - 1

    out = torch.zeros(batch_size, 1, num_kv_heads, head_dim, dtype=q.dtype, device=q.device)
    score_buf = torch.zeros(batch_size, num_kv_heads, max_context_len, dtype=torch.float32, device=q.device)

    if q.dtype == torch.float16:
        output_dtype = 0
    elif q.dtype == torch.bfloat16:
        output_dtype = 1
    else:
        output_dtype = 2

    grid = (batch_size * num_kv_heads,)

    fused_dequant_attention_int8_kernel[grid](
        q, k_cache, v_cache, k_scale, v_scale,
        block_tables, context_lens, score_buf, out,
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
        OUTPUT_DTYPE=output_dtype,
    )

    return out


def fused_dequant_attention_fp8(
    q: torch.Tensor,              # (batch_size, num_kv_heads, head_dim) bf16/fp16
    k_cache: torch.Tensor,        # FP8 (num_blocks, block_size, num_kv_heads * head_dim)
    v_cache: torch.Tensor,        # FP8
    k_scale: torch.Tensor,        # FP32 (num_blocks, block_size, num_kv_heads)
    v_scale: torch.Tensor,        # FP32
    block_tables: torch.Tensor,   # int32 (batch_size, max_blocks)
    context_lens: torch.Tensor,   # int32 (batch_size,)
    softmax_scale: float,
    block_size: int,
    format: str = 'fp8_e4m3',
) -> torch.Tensor:
    batch_size, num_kv_heads, head_dim = q.shape
    max_blocks = block_tables.shape[1]
    max_context_len = context_lens.max().item()

    assert head_dim == triton.next_power_of_2(head_dim), f"head_dim must be power of 2, got {head_dim}"
    assert block_size > 0 and (block_size & (block_size - 1)) == 0, f"block_size must be power of 2, got {block_size}"

    block_shift = int(math.log2(block_size))
    block_mask = block_size - 1

    out = torch.zeros(batch_size, 1, num_kv_heads, head_dim, dtype=q.dtype, device=q.device)
    score_buf = torch.zeros(batch_size, num_kv_heads, max_context_len, dtype=torch.float32, device=q.device)

    if q.dtype == torch.float16:
        output_dtype = 0
    elif q.dtype == torch.bfloat16:
        output_dtype = 1
    else:
        output_dtype = 2

    grid = (batch_size * num_kv_heads,)

    if format == 'fp8_e4m3':
        kernel = fused_dequant_attention_fp8_e4m3_kernel
    elif format == 'fp8_e5m2':
        kernel = fused_dequant_attention_fp8_e5m2_kernel
    else:
        raise ValueError(f"Unknown FP8 format: {format}")

    kernel[grid](
        q, k_cache, v_cache, k_scale, v_scale,
        block_tables, context_lens, score_buf, out,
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
        OUTPUT_DTYPE=output_dtype,
    )

    return out
