import argparse
import torch

from fused_qkv_norm_rope.fused_kernel_v0 import fused_qkv_norm_rope


def make_cos_sin_cache(max_pos, head_dim, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float, device='cuda') / head_dim))
    t = torch.arange(max_pos, dtype=torch.float, device='cuda')
    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
    return cache


def make_test_data(N, num_heads, num_kv_heads, head_dim, dtype, max_pos=131072):
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    qkv = torch.randn(N, q_size + 2 * kv_size, dtype=dtype, device='cuda')
    positions = torch.randint(0, max_pos, (N,), device='cuda').to(torch.int32)
    cos_sin_cache = make_cos_sin_cache(max_pos, head_dim)
    q_norm_weight = torch.randn(head_dim, device='cuda').abs() + 0.5
    k_norm_weight = torch.randn(head_dim, device='cuda').abs() + 0.5
    return qkv, positions, cos_sin_cache, q_norm_weight, k_norm_weight


def main(warmup_only=False):
    N, num_heads, num_kv_heads, head_dim = 64, 16, 8, 128
    qkv, positions, cos_sin_cache, q_norm_w, k_norm_w = make_test_data(
        N, num_heads, num_kv_heads, head_dim, torch.bfloat16,
    )

    out = fused_qkv_norm_rope(qkv, positions, cos_sin_cache, q_norm_w, k_norm_w,
                               num_heads, num_kv_heads, head_dim)
    torch.cuda.synchronize()

    if warmup_only:
        return

    out = fused_qkv_norm_rope(qkv, positions, cos_sin_cache, q_norm_w, k_norm_w,
                               num_heads, num_kv_heads, head_dim)
    torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup-only", action="store_true")
    args = parser.parse_args()
    main(warmup_only=args.warmup_only)
