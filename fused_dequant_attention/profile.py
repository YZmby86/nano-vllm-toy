import argparse
import math
import torch
import torch.cuda.nvtx as nvtx

from fused_kernel import fused_dequant_attention


def make_paged_kv_cache(batch_size, context_lens, num_kv_heads, head_dim, block_size, total_num_blocks, max_blocks_per_seq):
    D = num_kv_heads * head_dim
    k_cache = (torch.randn(total_num_blocks, block_size, D, device='cuda') * 10).to(torch.int8)
    v_cache = (torch.randn(total_num_blocks, block_size, D, device='cuda') * 10).to(torch.int8)
    k_scale = torch.randn(total_num_blocks, block_size, num_kv_heads, dtype=torch.float32, device='cuda').abs() + 0.01
    v_scale = torch.randn(total_num_blocks, block_size, num_kv_heads, dtype=torch.float32, device='cuda').abs() + 0.01
    block_tables = torch.full((batch_size, max_blocks_per_seq), -1, dtype=torch.int32, device='cuda')
    block_id = 0
    for b in range(batch_size):
        n_blocks = (context_lens[b] + block_size - 1) // block_size
        for i in range(n_blocks):
            block_tables[b, i] = block_id
            block_id += 1
    return k_cache, v_cache, k_scale, v_scale, block_tables


def main(warmup_only=False):
    batch_size, num_kv_heads, head_dim, block_size = 4, 8, 128, 256
    ctx_len = 2048
    dtype = torch.bfloat16

    context_lens = torch.full((batch_size,), ctx_len, dtype=torch.int32, device='cuda')
    max_blocks_per_seq = (ctx_len + block_size - 1) // block_size + 2
    total_num_blocks = batch_size * max_blocks_per_seq
    
    k_cache, v_cache, k_scale, v_scale, block_tables = make_paged_kv_cache(
        batch_size, context_lens, num_kv_heads, head_dim, block_size, total_num_blocks, max_blocks_per_seq,
    )
    q = torch.randn(batch_size, num_kv_heads, head_dim, dtype=dtype, device='cuda')
    softmax_scale = head_dim ** -0.5

    # ========== 阶段1: 初始化完成 ==========
    nvtx.range_push("INIT_COMPLETE")
    torch.cuda.synchronize()
    nvtx.range_pop()

    # ========== 阶段2: Warmup (触发JIT编译) ==========
    nvtx.range_push("WARMUP")
    print("Starting warmup for JIT compilation...")
    for i in range(5):  # 增加warmup次数确保编译完成
        nvtx.range_push(f"warmup_iter_{i}")
        out = fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale,
                                       block_tables, context_lens, softmax_scale, block_size)
        nvtx.range_pop()
    torch.cuda.synchronize()
    print("Warmup complete!")
    nvtx.range_pop()

    if warmup_only:
        return

    # ========== 阶段3: 清空缓存，准备正式测试 ==========
    nvtx.range_push("PRE_BENCHMARK_SYNC")
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    nvtx.range_pop()

    # ========== 阶段4: 正式Benchmark ==========
    nvtx.range_push("FUSED_DEQUANT_ATTENTION_BENCHMARK")
    print("Starting benchmark...")
    
    # 先做一次预热（确保编译已完成）
    out = fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale,
                                   block_tables, context_lens, softmax_scale, block_size)
    
    # 正式测试循环 - 减少同步次数
    num_iterations = 20  # 增加迭代次数以获得更准确的统计
    for i in range(num_iterations):
        nvtx.range_push(f"benchmark_iter_{i}")
        out = fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale,
                                       block_tables, context_lens, softmax_scale, block_size)
        nvtx.range_pop()
    
    # 只在最后同步一次
    torch.cuda.synchronize()
    print(f"Benchmark complete! {num_iterations} iterations done.")
    nvtx.range_pop()

    # ========== 阶段5: 验证结果 ==========
    nvtx.range_push("POST_BENCHMARK_VERIFICATION")
    # 再做一次确保结果可用
    out = fused_dequant_attention(q, k_cache, v_cache, k_scale, v_scale,
                                   block_tables, context_lens, softmax_scale, block_size)
    torch.cuda.synchronize()
    nvtx.range_pop()
    
    print("All done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup-only", action="store_true")
    args = parser.parse_args()
    main(warmup_only=args.warmup_only)