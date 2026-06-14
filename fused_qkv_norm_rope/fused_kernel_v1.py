"""
减少block数量
"""
import torch
import triton
import triton.language as tl

@triton.jit
def fused_qkv_norm_rope_kernel(
    qkv_ptr,
    positions_ptr,
    cos_sin_cache_ptr,
    q_norm_weight_ptr,
    k_norm_weight_ptr,
    q_out_ptr,
    k_out_ptr,
    qkv_stride,
    cos_sin_stride,
    q_out_stride,
    k_out_stride,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    q_size: tl.constexpr,
    kv_size: tl.constexpr,
    eps: tl.constexpr,
    N,  # 传入总Token数用于Mask
    BLOCK_N: tl.constexpr,  # 新增：每个Block处理的Token数量
    OUTPUT_DTYPE: tl.constexpr,
):
    total_heads = num_heads + num_kv_heads
    idx = tl.program_id(0)
    
    # 计算当前Block负责的Token块索引和Head索引
    token_block_idx = idx // total_heads
    local_idx = idx % total_heads
    is_q = local_idx < num_heads
    head_idx = tl.where(is_q, local_idx, local_idx - num_heads)

    # 1. 计算 Token 维度的偏移和 Mask
    token_offsets = token_block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = token_offsets < N  # 防止越界

    # 2. 计算 QKV 的 2D 偏移量 (Shape: [BLOCK_N, half_dim])
    src_offset = tl.where(is_q, 0, q_size) + head_idx * head_dim
    qkv_offs = token_offsets[:, None] * qkv_stride + src_offset + tl.arange(0, half_dim)[None, :]
    
    # 3. 加载 QKV 数据 (使用 2D Tensor 提升内存合并效率)
    x1 = tl.load(qkv_ptr + qkv_offs, mask=mask_n[:, None]).to(tl.float32)
    x2 = tl.load(qkv_ptr + qkv_offs + half_dim, mask=mask_n[:, None]).to(tl.float32)

    # 4. 加载 Norm 权重 (1D，后续会自动广播到 2D)
    w_offs = tl.arange(0, half_dim)
    q_w1 = tl.load(q_norm_weight_ptr + w_offs)
    q_w2 = tl.load(q_norm_weight_ptr + w_offs + half_dim)
    k_w1 = tl.load(k_norm_weight_ptr + w_offs)
    k_w2 = tl.load(k_norm_weight_ptr + w_offs + half_dim)
    
    w1 = tl.where(is_q, q_w1, k_w1)
    w2 = tl.where(is_q, q_w2, k_w2)

    # 5. RMSNorm 计算 (在 half_dim 维度上求和，axis=1)
    var = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / head_dim
    rrms = 1.0 / tl.sqrt(var + eps)
    
    # 广播 rrms 和 weights 到 [BLOCK_N, half_dim]
    x1 = x1 * rrms[:, None] * w1[None, :]
    x2 = x2 * rrms[:, None] * w2[None, :]

    # 6. RoPE 计算
    pos = tl.load(positions_ptr + token_offsets, mask=mask_n)
    cos_offs = pos[:, None] * cos_sin_stride + tl.arange(0, half_dim)[None, :]
    
    cos = tl.load(cos_sin_cache_ptr + cos_offs, mask=mask_n[:, None]).to(tl.float32)
    sin = tl.load(cos_sin_cache_ptr + cos_offs + half_dim, mask=mask_n[:, None]).to(tl.float32)

    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin

    if OUTPUT_DTYPE == 0:
        y1_out = y1.to(tl.float16)
        y2_out = y2.to(tl.float16)
    elif OUTPUT_DTYPE == 1:
        y1_out = y1.to(tl.bfloat16)
        y2_out = y2.to(tl.bfloat16)
    else:
        y1_out = y1
        y2_out = y2

    # 7. 写回显存
    q_base = token_offsets[:, None] * q_out_stride + head_idx * head_dim
    k_base = token_offsets[:, None] * k_out_stride + head_idx * head_dim

    q_first = q_base + tl.arange(0, half_dim)[None, :]
    q_second = q_base + half_dim + tl.arange(0, half_dim)[None, :]
    k_first = k_base + tl.arange(0, half_dim)[None, :]
    k_second = k_base + half_dim + tl.arange(0, half_dim)[None, :]

    # 使用 if-else 避免 Tensor 与 Scalar 的 Mask 逻辑运算，Triton 编译器会自动优化此分支
    if is_q:
        tl.store(q_out_ptr + q_first, y1_out, mask=mask_n[:, None])
        tl.store(q_out_ptr + q_second, y2_out, mask=mask_n[:, None])
    else:
        tl.store(k_out_ptr + k_first, y1_out, mask=mask_n[:, None])
        tl.store(k_out_ptr + k_second, y2_out, mask=mask_n[:, None])


def fused_qkv_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = qkv.shape[0]
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim

    assert head_dim == triton.next_power_of_2(head_dim), f"head_dim must be power of 2, got {head_dim}"

    q = torch.empty(N, num_heads, head_dim, dtype=qkv.dtype, device=qkv.device)
    k = torch.empty(N, num_kv_heads, head_dim, dtype=qkv.dtype, device=qkv.device)
    v = qkv[:, q_size + kv_size:].view(N, num_kv_heads, head_dim).contiguous()

    if qkv.dtype == torch.float16:
        output_dtype = 0
    elif qkv.dtype == torch.bfloat16:
        output_dtype = 1
    else:
        output_dtype = 2

    total_heads = num_heads + num_kv_heads
    
    # 核心优化：引入 BLOCK_N，推荐设置为 16 或 32
    BLOCK_N = 16 
    grid = (triton.cdiv(N, BLOCK_N) * total_heads,)

    fused_qkv_norm_rope_kernel[grid](
        qkv,
        positions,
        cos_sin_cache,
        q_norm_weight,
        k_norm_weight,
        q,
        k,
        qkv.stride(0),
        cos_sin_cache.stride(0),
        q.stride(0),
        k.stride(0),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        half_dim=head_dim // 2,
        q_size=q_size,
        kv_size=kv_size,
        eps=eps,
        N=N,
        BLOCK_N=BLOCK_N,
        OUTPUT_DTYPE=output_dtype,
    )

    return q, k, v