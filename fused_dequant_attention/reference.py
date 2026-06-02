import torch


def dequant_int8(int8_cache: torch.Tensor, scale: torch.Tensor,
                 num_kv_heads: int, head_dim: int) -> torch.Tensor:
    """Dequantize INT8 cache to FP32, matching kv_quant.py dequant_kvcache_kernel."""
    num_blocks, block_size, _ = int8_cache.shape
    # (num_blocks, block_size, num_kv_heads * head_dim) -> (num_slots, num_kv_heads, head_dim)
    x = int8_cache.float().view(num_blocks * block_size, num_kv_heads, head_dim)
    s = scale.view(num_blocks * block_size, num_kv_heads, 1)
    return x * s


def dequant_fp8(fp8_cache: torch.Tensor, scale: torch.Tensor,
                num_kv_heads: int, head_dim: int) -> torch.Tensor:
    """Dequantize FP8 cache to FP32."""
    num_blocks, block_size, _ = fp8_cache.shape
    x = fp8_cache.float().view(num_blocks * block_size, num_kv_heads, head_dim)
    s = scale.view(num_blocks * block_size, num_kv_heads, 1)
    return x * s


def reference_dequant_attention(
    q: torch.Tensor,              # (batch_size, num_kv_heads, head_dim) bf16/fp16
    k_cache: torch.Tensor,        # INT8/FP8 (num_blocks, block_size, num_kv_heads * head_dim)
    v_cache: torch.Tensor,        # INT8/FP8
    k_scale: torch.Tensor,        # FP32 (num_blocks, block_size, num_kv_heads)
    v_scale: torch.Tensor,        # FP32
    block_tables: torch.Tensor,   # int32 (batch_size, max_blocks)
    context_lens: torch.Tensor,   # int32 (batch_size,)
    softmax_scale: float,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    quant_format: str = "int8",
) -> torch.Tensor:
    """Reference: dequant entire cache, then flash_attn_with_kvcache."""
    from flash_attn import flash_attn_with_kvcache

    if quant_format == "int8":
        k_dequant = dequant_int8(k_cache, k_scale, num_kv_heads, head_dim)
        v_dequant = dequant_int8(v_cache, v_scale, num_kv_heads, head_dim)
    else:
        k_dequant = dequant_fp8(k_cache, k_scale, num_kv_heads, head_dim)
        v_dequant = dequant_fp8(v_cache, v_scale, num_kv_heads, head_dim)

    # k_dequant/v_dequant: (num_slots, num_kv_heads, head_dim)
    # flash_attn expects: (num_blocks, block_size, num_kv_heads, head_dim)
    num_blocks = k_cache.shape[0]
    k_dequant = k_dequant.view(num_blocks, block_size, num_kv_heads, head_dim).to(q.dtype)
    v_dequant = v_dequant.view(num_blocks, block_size, num_kv_heads, head_dim).to(q.dtype)

    o = flash_attn_with_kvcache(
        q.unsqueeze(1),  # (B, 1, H, D)
        k_dequant,       # (num_blocks, block_size, H, D)
        v_dequant,       # (num_blocks, block_size, H, D)
        cache_seqlens=context_lens,
        block_table=block_tables,
        softmax_scale=softmax_scale,
        causal=True,
    )
    return o  # (B, 1, H, D)


def reference_dequant_attention_manual(
    q: torch.Tensor,              # (batch_size, num_kv_heads, head_dim) bf16/fp16
    k_cache: torch.Tensor,        # INT8/FP8 (num_blocks, block_size, num_kv_heads * head_dim)
    v_cache: torch.Tensor,        # INT8/FP8
    k_scale: torch.Tensor,        # FP32 (num_blocks, block_size, num_kv_heads)
    v_scale: torch.Tensor,        # FP32
    block_tables: torch.Tensor,   # int32 (batch_size, max_blocks)
    context_lens: torch.Tensor,   # int32 (batch_size,)
    softmax_scale: float,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    quant_format: str = "int8",
) -> torch.Tensor:
    """Manual PyTorch reference (no flash_attn dependency) for validation."""
    batch_size = q.shape[0]

    if quant_format == "int8":
        k_all = dequant_int8(k_cache, k_scale, num_kv_heads, head_dim)
        v_all = dequant_int8(v_cache, v_scale, num_kv_heads, head_dim)
    else:
        k_all = dequant_fp8(k_cache, k_scale, num_kv_heads, head_dim)
        v_all = dequant_fp8(v_cache, v_scale, num_kv_heads, head_dim)
    # k_all, v_all: (num_slots, num_kv_heads, head_dim)

    output = torch.zeros(batch_size, 1, num_kv_heads, head_dim, dtype=torch.float32, device=q.device)

    for b in range(batch_size):
        ctx_len = context_lens[b].item()
        if ctx_len == 0:
            continue
        # Gather K/V for this sequence
        slots = []
        for i in range(block_tables.shape[1]):
            blk = block_tables[b, i].item()
            if blk < 0:
                break
            for p in range(block_size):
                if len(slots) >= ctx_len:
                    break
                slots.append(blk * block_size + p)
        slots = slots[:ctx_len]
        slot_tensor = torch.tensor(slots, device=q.device)

        k_seq = k_all[slot_tensor]  # (ctx_len, num_kv_heads, head_dim)
        v_seq = v_all[slot_tensor]  # (ctx_len, num_kv_heads, head_dim)

        q_b = q[b].float()  # (num_kv_heads, head_dim)
        # scores: (num_kv_heads, ctx_len)
        scores = torch.einsum("hd,nhd->hn", q_b, k_seq.float()) * softmax_scale
        # causal mask: for decode, query position is at the end, so all previous positions are valid
        attn = torch.softmax(scores, dim=-1)  # (num_kv_heads, ctx_len)
        # out: (num_kv_heads, head_dim)
        out = torch.einsum("hn,nhd->hd", attn, v_seq.float())
        output[b, 0] = out.to(output.dtype)

    return output.to(q.dtype)
