import torch
import triton
import triton.language as tl

@triton.jit
def fused_dequant_attention_int8_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, k_scale_ptr, v_scale_ptr,
    block_tables_ptr, context_lens_ptr,
    out_ptr, out_exp_sum_ptr, out_max_ptr,
    softmax_scale, num_chunks,
    batch_size: tl.constexpr, num_kv_heads: tl.constexpr, head_dim: tl.constexpr,
    block_size: tl.constexpr, max_blocks: tl.constexpr,
    BLOCK_N: tl.constexpr, OUTPUT_DTYPE: tl.constexpr,
):
    idx = tl.program_id(0)
    chunk_idx = tl.program_id(1)
    seq_idx = idx // num_kv_heads
    head_idx = idx % num_kv_heads

    if seq_idx >= batch_size: return

    ctx_len = tl.load(context_lens_ptr + seq_idx)
    if ctx_len == 0: return

    start_n = chunk_idx * BLOCK_N
    if start_n >= ctx_len: return
    end_n = tl.minimum(start_n + BLOCK_N, ctx_len)

    q_base = seq_idx * (num_kv_heads * head_dim) + head_idx * head_dim
    q = tl.load(q_ptr + q_base + tl.arange(0, head_dim)).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([head_dim], dtype=tl.float32)

    offs_token = tl.arange(0, block_size)
    offs_d = tl.arange(0, head_dim)
    kv_stride = num_kv_heads * head_dim

    MAX_BLOCKS_PER_CHUNK: tl.constexpr = (BLOCK_N + block_size - 1) // block_size
    start_block = start_n // block_size

    for i in range(MAX_BLOCKS_PER_CHUNK):
        block_idx = start_block + i
        block_token_start = block_idx * block_size
        
        if block_token_start < end_n and block_idx < max_blocks:
            physical_block = tl.load(block_tables_ptr + seq_idx * max_blocks + block_idx)
            
            if physical_block  >= 0:
                kv_base = physical_block * block_size * kv_stride + head_idx * head_dim
                
                # 🌟 优化：适配新的 Scale Layout [blocks, heads, block_size]
                k_scale_base = physical_block * (num_kv_heads * block_size) + head_idx * block_size
                k_scale_offsets = k_scale_base + offs_token
                k_scale = tl.load(k_scale_ptr + k_scale_offsets, eviction_policy='evict_last')
                k_scale = k_scale[:, None]
                
                # ✅ 新代码：寄存器分块 (Register Tiling) 计算 QK
                TILE_D: tl.constexpr = 32 
                qk = tl.zeros([BLOCK_N], dtype=tl.float32)

                for d_start in range(0, head_dim, TILE_D):
                    offs_d_tile = d_start + tl.arange(0, TILE_D) # 🌟 使用新变量名，避免与外部 offs_d 冲突
                    
                    # 1. 加载 K 的一个 Tile [BLOCK_N, 32]
                    kv_offsets_tile = kv_base + offs_token[:, None] * kv_stride + offs_d_tile[None, :]
                    k_int8_tile = tl.load(k_cache_ptr + kv_offsets_tile, eviction_policy='evict_last')
                    k_tile = k_int8_tile.to(tl.float32) * k_scale 
                    
                    # 2. 从 L1 Cache 重新加载 Q 的一个 Tile [32] (Q 极小，L1 命中率为 100%，开销忽略不计)
                    q_tile = tl.load(q_ptr + q_base + offs_d_tile)
                    
                    # 3. 累加点积结果
                    qk += tl.sum(q_tile[None, :] * k_tile, axis=1)

                qk = qk * softmax_scale
                
                token_ids = block_token_start + offs_token
                mask = (token_ids  >= start_n)  & (token_ids  < end_n)
                qk = tl.where(mask, qk, -float("inf"))

                m_new = tl.maximum(m_i, tl.max(qk, axis=0))
                alpha = tl.exp(tl.where(m_i == -float("inf"), 0.0, m_i - m_new))
                qk_shifted = qk - m_new
                p = tl.where(mask, tl.exp(qk_shifted), 0.0)
                l_new = l_i * alpha + tl.sum(p, axis=0)

                # 🌟 V 的加载保持使用完整的 offs_d (128维)，避免复杂的张量切片赋值
                kv_offsets = kv_base + offs_token[:, None] * kv_stride + offs_d[None, :]
                v_int8 = tl.load(v_cache_ptr + kv_offsets, eviction_policy='evict_last')
                
                v_scale_base = physical_block * (num_kv_heads * block_size) + head_idx * block_size
                v_scale_offsets = v_scale_base + offs_token
                v_scale = tl.load(v_scale_ptr + v_scale_offsets, eviction_policy='evict_last')
                v_scale = v_scale[:, None]
                
                # 减少类型转换，直接转 fp32
                v = v_int8.to(tl.float32) * v_scale
                acc = acc * alpha + tl.sum(p.to(tl.float32)[:, None] * v, axis=0)
                
                m_i = m_new
                l_i = l_new

    out_base = seq_idx * (num_kv_heads * num_chunks * head_dim) + head_idx * (num_chunks * head_dim) + chunk_idx * head_dim
    exp_sum_base = seq_idx * (num_kv_heads * num_chunks) + head_idx * num_chunks + chunk_idx

    if OUTPUT_DTYPE == 1:
        tl.store(out_ptr + out_base + tl.arange(0, head_dim), acc.to(tl.bfloat16))
    else:
        tl.store(out_ptr + out_base + tl.arange(0, head_dim), acc)

    tl.store(out_exp_sum_ptr + exp_sum_base, l_i)
    tl.store(out_max_ptr + exp_sum_base, m_i)

@triton.jit
def fused_attention_reduce_kernel(
    out_ptr, out_exp_sum_ptr, out_max_ptr, final_out_ptr,
    batch_size: tl.constexpr, num_kv_heads: tl.constexpr, head_dim: tl.constexpr,
    num_chunks, MAX_CHUNKS: tl.constexpr, OUTPUT_DTYPE: tl.constexpr,
):
    idx = tl.program_id(0)
    seq_idx = idx // num_kv_heads
    head_idx = idx % num_kv_heads
    if seq_idx >= batch_size: return

    m_final = -float("inf")
    l_final = 0.0
    acc_final = tl.zeros([head_dim], dtype=tl.float32)

    for chunk_idx in range(MAX_CHUNKS):
        if chunk_idx < num_chunks:
            out_base = seq_idx * (num_kv_heads * num_chunks * head_dim) + head_idx * (num_chunks * head_dim) + chunk_idx * head_dim
            exp_sum_base = seq_idx * (num_kv_heads * num_chunks) + head_idx * num_chunks + chunk_idx
            
            m_i = tl.load(out_max_ptr + exp_sum_base)
            l_i = tl.load(out_exp_sum_ptr + exp_sum_base)
            
            if m_i > -float("inf"):
                m_new = tl.maximum(m_final, m_i)
                alpha_final = tl.exp(tl.where(m_final == -float("inf"), 0.0, m_final - m_new))
                alpha_i = tl.exp(m_i - m_new)
                
                l_new = l_final * alpha_final + l_i * alpha_i
                acc_i = tl.load(out_ptr + out_base + tl.arange(0, head_dim)).to(tl.float32)
                acc_final = acc_final * alpha_final + acc_i * alpha_i
                
                m_final = m_new
                l_final = l_new

    if l_final > 0.0:
        acc_final /= l_final

    final_out_base = seq_idx * (num_kv_heads * head_dim) + head_idx * head_dim
    if OUTPUT_DTYPE == 1:
        tl.store(final_out_ptr + final_out_base + tl.arange(0, head_dim), acc_final.to(tl.bfloat16))
    else:
        tl.store(final_out_ptr + final_out_base + tl.arange(0, head_dim), acc_final)

def fused_dequant_attention(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    k_scale: torch.Tensor, v_scale: torch.Tensor,
    block_tables: torch.Tensor, context_lens: torch.Tensor,
    softmax_scale: float, block_size: int,
    BLOCK_N: int = 256, 
) -> torch.Tensor:
    

    batch_size, num_kv_heads, head_dim = q.shape
    max_blocks = block_tables.shape[1]
    if batch_size == 0 or context_lens.max().item() == 0:
        return torch.zeros_like(q)

    max_context_len = context_lens.max().item()
    num_chunks = triton.cdiv(max_context_len, BLOCK_N)
    
    num_warps = 4 
    num_stages = 1

    MAX_CHUNKS = triton.cdiv(max_blocks * block_size, BLOCK_N)

    partial_outputs = torch.zeros(batch_size, num_kv_heads, num_chunks, head_dim, dtype=q.dtype, device=q.device)
    partial_exp_sums = torch.zeros(batch_size, num_kv_heads, num_chunks, dtype=torch.float32, device=q.device)
    partial_maxs = torch.full((batch_size, num_kv_heads, num_chunks), -float("inf"), dtype=torch.float32, device=q.device)
    final_out = torch.zeros(batch_size, num_kv_heads, head_dim, dtype=q.dtype, device=q.device)

    output_dtype = 1 if q.dtype == torch.bfloat16 else (0 if q.dtype == torch.float16 else 2)
    grid = (batch_size * num_kv_heads, num_chunks)

    fused_dequant_attention_int8_kernel[grid](
        q, k_cache, v_cache, k_scale, v_scale, block_tables, context_lens,
        partial_outputs, partial_exp_sums, partial_maxs,
        softmax_scale=softmax_scale, num_chunks=num_chunks,
        batch_size=batch_size, num_kv_heads=num_kv_heads, head_dim=head_dim,
        block_size=block_size, max_blocks=max_blocks,
        BLOCK_N=BLOCK_N, OUTPUT_DTYPE=output_dtype,
        num_warps=num_warps, num_stages=num_stages,
    )

    reduce_grid = (batch_size * num_kv_heads,)
    fused_attention_reduce_kernel[reduce_grid](
        partial_outputs, partial_exp_sums, partial_maxs, final_out,
        batch_size=batch_size, num_kv_heads=num_kv_heads, head_dim=head_dim,
        num_chunks=num_chunks, MAX_CHUNKS=MAX_CHUNKS, OUTPUT_DTYPE=output_dtype,
        num_warps=4,
    )
    return final_out