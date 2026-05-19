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
    OUTPUT_DTYPE: tl.constexpr,
):
    total_heads = num_heads + num_kv_heads
    idx = tl.program_id(0)
    token_idx = idx // total_heads
    local_idx = idx % total_heads
    is_q = local_idx < num_heads
    head_idx = tl.where(is_q, local_idx, local_idx - num_heads)

    src_offset = tl.where(is_q, 0, q_size) + head_idx * head_dim
    qkv_base = token_idx * qkv_stride + src_offset

    first_off = qkv_base + tl.arange(0, half_dim)
    second_off = qkv_base + half_dim + tl.arange(0, half_dim)
    x1 = tl.load(qkv_ptr + first_off).to(tl.float32)
    x2 = tl.load(qkv_ptr + second_off).to(tl.float32)

    w_first = tl.arange(0, half_dim)
    w_second = half_dim + tl.arange(0, half_dim)
    q_w1 = tl.load(q_norm_weight_ptr + w_first)
    q_w2 = tl.load(q_norm_weight_ptr + w_second)
    k_w1 = tl.load(k_norm_weight_ptr + w_first)
    k_w2 = tl.load(k_norm_weight_ptr + w_second)
    w1 = tl.where(is_q, q_w1, k_w1)
    w2 = tl.where(is_q, q_w2, k_w2)

    var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / head_dim
    rrms = 1.0 / tl.sqrt(var + eps)
    x1 = x1 * rrms * w1
    x2 = x2 * rrms * w2

    pos = tl.load(positions_ptr + token_idx)
    cos_base = pos * cos_sin_stride
    cos_off = cos_base + tl.arange(0, half_dim)
    cos = tl.load(cos_sin_cache_ptr + cos_off).to(tl.float32)
    sin = tl.load(cos_sin_cache_ptr + cos_off + half_dim).to(tl.float32)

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

    q_base = token_idx * q_out_stride + head_idx * head_dim
    k_base = token_idx * k_out_stride + head_idx * head_dim

    q_first = q_base + tl.arange(0, half_dim)
    q_second = q_base + half_dim + tl.arange(0, half_dim)
    k_first = k_base + tl.arange(0, half_dim)
    k_second = k_base + half_dim + tl.arange(0, half_dim)

    tl.store(q_out_ptr + q_first, y1_out, mask=is_q)
    tl.store(q_out_ptr + q_second, y2_out, mask=is_q)
    tl.store(k_out_ptr + k_first, y1_out, mask=~is_q)
    tl.store(k_out_ptr + k_second, y2_out, mask=~is_q)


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
    grid = (N * total_heads,)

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
        OUTPUT_DTYPE=output_dtype,
    )

    return q, k, v
