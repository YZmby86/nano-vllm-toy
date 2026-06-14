import argparse
import torch

from reference import make_test_data
from fused_kernel import turboquant_fused_decode


def main(warmup_only=False):
    data = make_test_data(
        batch_size=1, num_heads=4, num_tokens=512, head_dim=128,
        key_bits=3, value_bits=2, group_size=32,
        device='cuda', dtype=torch.bfloat16, seed=0,
    )

    out = turboquant_fused_decode(
        data["query"], data["Pi"], data["S"], data["centroids"],
        data["mse_packed"], data["qjl_signs"],
        data["norms"], data["residual_norms"],
        data["v_unpacked"], data["v_scales"], data["v_zeros"],
        data["mse_bits"], data["qjl_scale"], data["sm_scale"],
        group_size=data["group_size"],
    )
    torch.cuda.synchronize()

    if warmup_only:
        return

    out = turboquant_fused_decode(
        data["query"], data["Pi"], data["S"], data["centroids"],
        data["mse_packed"], data["qjl_signs"],
        data["norms"], data["residual_norms"],
        data["v_unpacked"], data["v_scales"], data["v_zeros"],
        data["mse_bits"], data["qjl_scale"], data["sm_scale"],
        group_size=data["group_size"],
    )
    torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup-only", action="store_true")
    args = parser.parse_args()
    main(warmup_only=args.warmup_only)
