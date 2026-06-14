import argparse
import torch

from fused_kernel import rms_norm


def main(warmup_only=False):
    N, hidden_size = 64, 4096
    x = torch.randn(N, hidden_size, dtype=torch.bfloat16, device='cuda')
    weight = torch.randn(hidden_size, device='cuda').abs() + 0.5

    # First call: triggers Triton JIT compilation
    out = rms_norm(x, weight)
    torch.cuda.synchronize()

    if warmup_only:
        return

    # Second call: profiled by nsys/ncu (no JIT overhead)
    out = rms_norm(x, weight)
    torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup-only", action="store_true")
    args = parser.parse_args()
    main(warmup_only=args.warmup_only)
