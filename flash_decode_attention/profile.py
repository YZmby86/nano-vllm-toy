import argparse
import math
import torch

from flash_decode_kernel import flash_decode_attention


def make_paged_kv_cache_int8(batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks):
    D = num_kv_heads * head_dim
    k_cache = (torch.randn(num_blocks, block_size, D, device='cuda') * 10).to(torch.int8)
    v_cache = (torch.randn(num_blocks, block_size, D, device='cuda') * 10).to(torch.int8)
    k_scale = torch.randn(num_blocks, block_size, num_kv_heads, dtype=torch.float32, device='cuda').abs() + 0.01
    v_scale = torch.randn(num_blocks, block_size, num_kv_heads, dtype=torch.float32, device='cuda').abs() + 0.01
    block_tables = torch.full((batch_size, num_blocks), -1, dtype=torch.int32, device='cuda')
    block_id = 0
    for b in range(batch_size):
        n_blocks = (context_lens[b] + block_size - 1) // block_size
        for i in range(n_blocks):
            block_tables[b, i] = block_id
            block_id += 1
    return k_cache, v_cache, k_scale, v_scale, block_tables


def main(warmup_only=False):
    batch_size, num_kv_heads, head_dim, block_size = 1, 8, 128, 256
    ctx_len = 2048
    dtype = torch.bfloat16

    context_lens = torch.tensor([ctx_len], dtype=torch.int32, device='cuda')
    num_blocks = (ctx_len + block_size - 1) // block_size + 2
    k_cache, v_cache, k_scale, v_scale, block_tables = make_paged_kv_cache_int8(
        batch_size, context_lens, num_kv_heads, head_dim, block_size, num_blocks,
    )
    q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device='cuda')
    softmax_scale = head_dim ** -0.5

    out = flash_decode_attention(
        q, k_cache, v_cache,
        k_scale=k_scale, v_scale=v_scale,
        block_tables=block_tables,
        context_lens=context_lens,
        softmax_scale=softmax_scale,
        block_size=block_size,
    )
    torch.cuda.synchronize()

    if warmup_only:
        return

    out = flash_decode_attention(
        q, k_cache, v_cache,
        k_scale=k_scale, v_scale=v_scale,
        block_tables=block_tables,
        context_lens=context_lens,
        softmax_scale=softmax_scale,
        block_size=block_size,
    )
    torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup-only", action="store_true")
    args = parser.parse_args()
    main(warmup_only=args.warmup_only)
