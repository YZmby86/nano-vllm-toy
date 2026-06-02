import torch


def dequant_int8(int8_cache: torch.Tensor, scale: torch.Tensor,
                 num_kv_heads: int, head_dim: int) -> torch.Tensor:
    """Dequantize INT8 cache to FP32, matching kv_quant.py dequant_kvcache_kernel."""
    num_blocks, block_size, _ = int8_cache.shape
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


def _gather_paged_slots(block_tables, context_lens, block_size, batch_idx):
    """Gather valid slot indices for a sequence from paged block tables."""
    slots = []
    for i in range(block_tables.shape[1]):
        blk = block_tables[batch_idx, i].item()
        if blk < 0:
            break
        for p in range(block_size):
            if len(slots) >= context_lens[batch_idx].item():
                break
            slots.append(blk * block_size + p)
    return slots[:context_lens[batch_idx].item()]


def reference_attention_manual(
    q: torch.Tensor,              # (batch_size, num_kv_heads, head_dim) bf16/fp16
    k_cache: torch.Tensor,        # (num_blocks, block_size, num_kv_heads, head_dim)
    v_cache: torch.Tensor,        # same shape and dtype as k_cache
    block_tables: torch.Tensor,   # int32 (batch_size, max_blocks)
    context_lens: torch.Tensor,   # int32 (batch_size,)
    softmax_scale: float,
    block_size: int,
) -> torch.Tensor:
    """Manual PyTorch reference for paged FP16/BF16 decode attention."""
    batch_size, num_kv_heads, head_dim = q.shape
    output = torch.zeros(batch_size, 1, num_kv_heads, head_dim,
                         dtype=torch.float32, device=q.device)

    for b in range(batch_size):
        ctx_len = context_lens[b].item()
        if ctx_len == 0:
            continue
        slots = _gather_paged_slots(block_tables, context_lens, block_size, b)
        slot_tensor = torch.tensor(slots, device=q.device)

        # k_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        num_blocks = k_cache.shape[0]
        k_flat = k_cache.reshape(num_blocks * block_size, num_kv_heads, head_dim)
        v_flat = v_cache.reshape(num_blocks * block_size, num_kv_heads, head_dim)
        k_seq = k_flat[slot_tensor]  # (ctx_len, num_kv_heads, head_dim)
        v_seq = v_flat[slot_tensor]

        q_b = q[b].float()  # (num_kv_heads, head_dim)
        scores = torch.einsum("hd,nhd->hn", q_b, k_seq.float()) * softmax_scale
        attn = torch.softmax(scores, dim=-1)
        out = torch.einsum("hn,nhd->hd", attn, v_seq.float())
        output[b, 0] = out

    return output.to(q.dtype)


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
    """Manual PyTorch reference for paged INT8/FP8 decode attention with dequant."""
    batch_size = q.shape[0]
    if quant_format == "int8":
        k_all = dequant_int8(k_cache, k_scale, num_kv_heads, head_dim)
        v_all = dequant_int8(v_cache, v_scale, num_kv_heads, head_dim)
    else:
        k_all = dequant_fp8(k_cache, k_scale, num_kv_heads, head_dim)
        v_all = dequant_fp8(v_cache, v_scale, num_kv_heads, head_dim)

    output = torch.zeros(batch_size, 1, num_kv_heads, head_dim,
                         dtype=torch.float32, device=q.device)

    for b in range(batch_size):
        ctx_len = context_lens[b].item()
        if ctx_len == 0:
            continue
        slots = _gather_paged_slots(block_tables, context_lens, block_size, b)
        slot_tensor = torch.tensor(slots, device=q.device)

        k_seq = k_all[slot_tensor]  # (ctx_len, num_kv_heads, head_dim)
        v_seq = v_all[slot_tensor]

        q_b = q[b].float()
        scores = torch.einsum("hd,nhd->hn", q_b, k_seq.float()) * softmax_scale
        attn = torch.softmax(scores, dim=-1)
        out = torch.einsum("hn,nhd->hd", attn, v_seq.float())
        output[b, 0] = out

    return output.to(q.dtype)


def reference_attention_contiguous(
    q: torch.Tensor,              # (batch_size, num_kv_heads, head_dim)
    k_cache: torch.Tensor,        # (batch_size, max_context_len, num_kv_heads, head_dim)
    v_cache: torch.Tensor,        # same
    context_lens: torch.Tensor,   # (batch_size,) int32
    softmax_scale: float,
) -> torch.Tensor:
    """Manual PyTorch reference for contiguous (non-paged) decode attention."""
    batch_size, num_kv_heads, head_dim = q.shape
    output = torch.zeros(batch_size, 1, num_kv_heads, head_dim,
                         dtype=torch.float32, device=q.device)

    for b in range(batch_size):
        ctx_len = context_lens[b].item()
        if ctx_len == 0:
            continue
        k_seq = k_cache[b, :ctx_len].float()  # (ctx_len, H, D)
        v_seq = v_cache[b, :ctx_len].float()

        q_b = q[b].float()
        scores = torch.einsum("hd,nhd->hn", q_b, k_seq) * softmax_scale
        attn = torch.softmax(scores, dim=-1)
        out = torch.einsum("hn,nhd->hd", attn, v_seq)
        output[b, 0] = out

    return output.to(q.dtype)
