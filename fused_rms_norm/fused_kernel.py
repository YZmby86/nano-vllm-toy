import torch
import triton
import triton.language as tl


@triton.jit
def rms_norm_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    x_stride,
    out_stride,
    hidden_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    eps: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
):
    row = tl.program_id(0)
    row_offset = row * x_stride

    # Pass 1: compute sum of squares for variance
    _sum_sq = tl.zeros([1], dtype=tl.float32)
    for off in range(0, hidden_size, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        x_block = tl.load(x_ptr + row_offset + cols).to(tl.float32)
        _sum_sq += tl.sum(x_block * x_block, axis=0)

    var = _sum_sq / hidden_size
    rrms = 1.0 / tl.sqrt(var + eps)

    # Pass 2: normalize, scale by weight, store
    out_row_offset = row * out_stride
    for off in range(0, hidden_size, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        x_block = tl.load(x_ptr + row_offset + cols).to(tl.float32)
        w_block = tl.load(weight_ptr + cols)
        y = x_block * rrms * w_block

        if OUTPUT_DTYPE == 0:
            y_out = y.to(tl.float16)
        elif OUTPUT_DTYPE == 1:
            y_out = y.to(tl.bfloat16)
        else:
            y_out = y

        tl.store(out_ptr + out_row_offset + cols, y_out)


@triton.jit
def add_rms_norm_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    residual_out_ptr,
    x_stride,
    residual_stride,
    out_stride,
    residual_out_stride,
    hidden_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    eps: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
):
    row = tl.program_id(0)
    x_row_offset = row * x_stride
    res_row_offset = row * residual_stride

    # Pass 1: add residual and compute sum of squares
    _sum_sq = tl.zeros([1], dtype=tl.float32)
    for off in range(0, hidden_size, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        x_block = tl.load(x_ptr + x_row_offset + cols).to(tl.float32)
        r_block = tl.load(residual_ptr + res_row_offset + cols).to(tl.float32)
        x_sum = x_block + r_block
        _sum_sq += tl.sum(x_sum * x_sum, axis=0)

    var = _sum_sq / hidden_size
    rrms = 1.0 / tl.sqrt(var + eps)

    # Pass 2: normalize, write residual_out and out
    out_row_offset = row * out_stride
    res_out_row_offset = row * residual_out_stride
    for off in range(0, hidden_size, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        x_block = tl.load(x_ptr + x_row_offset + cols).to(tl.float32)
        r_block = tl.load(residual_ptr + res_row_offset + cols).to(tl.float32)
        x_sum = x_block + r_block
        w_block = tl.load(weight_ptr + cols)
        y = x_sum * rrms * w_block

        if OUTPUT_DTYPE == 0:
            res_out = x_sum.to(tl.float16)
            y_out = y.to(tl.float16)
        elif OUTPUT_DTYPE == 1:
            res_out = x_sum.to(tl.bfloat16)
            y_out = y.to(tl.bfloat16)
        else:
            res_out = x_sum
            y_out = y

        tl.store(residual_out_ptr + res_out_row_offset + cols, res_out)
        tl.store(out_ptr + out_row_offset + cols, y_out)


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    N, hidden_size = x.shape
    assert hidden_size == triton.next_power_of_2(hidden_size), (
        f"hidden_size must be power of 2, got {hidden_size}"
    )

    out = torch.empty_like(x)

    if x.dtype == torch.float16:
        output_dtype = 0
    elif x.dtype == torch.bfloat16:
        output_dtype = 1
    else:
        output_dtype = 2

    BLOCK_SIZE = min(hidden_size, 1024)
    grid = (N,)

    rms_norm_kernel[grid](
        x,
        weight,
        out,
        x.stride(0),
        out.stride(0),
        hidden_size=hidden_size,  # type: ignore
        BLOCK_SIZE=BLOCK_SIZE,  # type: ignore
        eps=eps,  # type: ignore
        OUTPUT_DTYPE=output_dtype,  # type: ignore
    )
    return out


def add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, hidden_size = x.shape
    assert hidden_size == triton.next_power_of_2(hidden_size), (
        f"hidden_size must be power of 2, got {hidden_size}"
    )

    out = torch.empty_like(x)
    residual_out = torch.empty_like(x)

    if x.dtype == torch.float16:
        output_dtype = 0
    elif x.dtype == torch.bfloat16:
        output_dtype = 1
    else:
        output_dtype = 2

    BLOCK_SIZE = min(hidden_size, 1024)
    grid = (N,)

    add_rms_norm_kernel[grid](
        x,
        residual,
        weight,
        out,
        residual_out,
        x.stride(0),
        residual.stride(0),
        out.stride(0),
        residual_out.stride(0),
        hidden_size=hidden_size,  # type: ignore
        BLOCK_SIZE=BLOCK_SIZE,  # type: ignore
        eps=eps,  # type: ignore
        OUTPUT_DTYPE=output_dtype,  # type: ignore
    )
    return out, residual_out
