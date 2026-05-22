import json
import math
import os
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Rotation matrices
# ---------------------------------------------------------------------------

def generate_rotation_matrix(d, device, dtype=torch.float32, seed=42):
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    G = torch.randn(d, d, generator=rng, dtype=torch.float32)
    Q, R = torch.linalg.qr(G)
    diag_sign = torch.sign(torch.diag(R))
    Q = Q * diag_sign.unsqueeze(0)
    return Q.to(device=device, dtype=dtype)


def generate_qjl_matrix(d, device, dtype=torch.float32, seed=12345):
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    S = torch.randn(d, d, generator=rng, dtype=torch.float32)
    return S.to(device=device, dtype=dtype)


def rotate_forward(x, Pi):
    return torch.matmul(x, Pi.T)


def rotate_backward(y, Pi):
    return torch.matmul(y, Pi)


# ---------------------------------------------------------------------------
# Codebook loading (pre-computed JSON files bundled with this module)
# ---------------------------------------------------------------------------

_CODEBOOK_CACHE = {}
_CODEBOOK_DIR = os.path.join(os.path.dirname(__file__), "codebooks")


def get_codebook(d, bits, device):
    key = (d, bits)
    if key in _CODEBOOK_CACHE:
        centroids, boundaries = _CODEBOOK_CACHE[key]
        return (centroids.to(device=device),
                boundaries.to(device=device))

    path = os.path.join(_CODEBOOK_DIR, f"codebook_d{d}_b{bits}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Codebook file not found: {path}. "
            f"Pre-computed codebooks for d={d} bits={bits} are required."
        )

    with open(path, "r") as f:
        cb = json.load(f)

    centroids = torch.tensor(cb["centroids"], dtype=torch.float32)
    boundaries = torch.tensor(cb["boundaries"], dtype=torch.float32)
    _CODEBOOK_CACHE[key] = (centroids, boundaries)
    return centroids.to(device=device), boundaries.to(device=device)


# ---------------------------------------------------------------------------
# Bit packing / unpacking utilities
# ---------------------------------------------------------------------------

def _get_packing_params(bits):
    if bits == 1:
        return 1, 8
    elif bits == 2:
        return 2, 4
    elif bits <= 4:
        return 4, 2
    else:
        return 8, 1


def pack_indices(indices, bits):
    d = indices.shape[-1]
    batch_shape = indices.shape[:-1]

    if bits == 1:
        vals_per_byte = 8
    elif bits == 2:
        vals_per_byte = 4
    elif bits <= 4:
        vals_per_byte = 2
        bits = 4
    else:
        return indices.to(torch.uint8)

    padded_d = ((d + vals_per_byte - 1) // vals_per_byte) * vals_per_byte
    if padded_d > d:
        indices = F.pad(indices.to(torch.uint8), (0, padded_d - d), value=0)

    reshaped = indices.to(torch.uint8).reshape(*batch_shape, -1, vals_per_byte)
    shifts = torch.arange(vals_per_byte, device=indices.device, dtype=torch.uint8) * bits
    packed = (reshaped << shifts).sum(dim=-1, dtype=torch.uint8)
    return packed


def unpack_indices(packed, bits, d):
    batch_shape = packed.shape[:-1]

    if bits == 1:
        vals_per_byte = 8
    elif bits == 2:
        vals_per_byte = 4
    elif bits <= 4:
        vals_per_byte = 2
        bits = 4
    else:
        return packed.long()

    mask = (1 << bits) - 1
    shifts = torch.arange(vals_per_byte, device=packed.device, dtype=torch.uint8) * bits
    unpacked = ((packed.unsqueeze(-1) >> shifts) & mask)
    unpacked = unpacked.reshape(*batch_shape, -1)
    return unpacked[..., :d].long()


def pack_qjl_signs(projected):
    signs = (projected > 0).to(torch.uint8)
    d = signs.shape[-1]
    if d % 8 != 0:
        signs = F.pad(signs, (0, 8 - d % 8), value=0)
    signs_reshaped = signs.reshape(*signs.shape[:-1], -1, 8)
    powers = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], device=signs.device, dtype=torch.uint8)
    return (signs_reshaped * powers).sum(dim=-1, dtype=torch.uint8)


def unpack_qjl_signs(packed, d):
    powers = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], device=packed.device, dtype=torch.uint8)
    unpacked = ((packed.unsqueeze(-1) & powers) > 0).float()
    signs = unpacked.reshape(*packed.shape[:-1], -1)[..., :d]
    return 2.0 * signs - 1.0


# ---------------------------------------------------------------------------
# Key quantization: TurboQuant MSE (Algorithm 1)
# ---------------------------------------------------------------------------

def quantize_keys_mse(x, centroids, boundaries, Pi, mse_bits):
    """Quantize keys using TurboQuant MSE.

    Args:
        x: (..., d) float  -- key vectors
        centroids: (2^b,) float32  -- codebook centroids
        boundaries: (2^b+1,) float32  -- codebook boundaries
        Pi: (d, d) float32  -- random orthogonal rotation matrix
        mse_bits: int

    Returns:
        packed: (..., packed_d) uint8  -- bit-packed indices
        norms: (...,) float  -- original L2 norms
    """
    norms = x.norm(dim=-1)
    x_unit = x / (norms.unsqueeze(-1) + 1e-10)

    y = rotate_forward(x_unit.float(), Pi)

    decision_boundaries = boundaries[1:-1]
    indices = torch.searchsorted(decision_boundaries, y.contiguous())

    packed = pack_indices(indices, mse_bits)
    return packed, norms


def dequantize_keys_mse(packed, norms, centroids, Pi, mse_bits, d):
    """Dequantize keys from TurboQuant MSE representation."""
    indices = unpack_indices(packed, mse_bits, d)

    y_hat = centroids[indices]
    x_hat = rotate_backward(y_hat, Pi)
    x_hat = x_hat * norms.unsqueeze(-1)
    return x_hat


# ---------------------------------------------------------------------------
# Key quantization: TurboQuant Prod (Algorithm 2) -- Inner product
# ---------------------------------------------------------------------------

def quantize_keys_prod(x, centroids_mse, boundaries_mse, Pi, S, key_bits):
    """Quantize keys using TurboQuant Prod (2-stage: MSE + QJL).

    Args:
        x: (..., d) float  -- key vectors
        centroids_mse: (2^(b-1),) float32  -- MSE-stage codebook
        boundaries_mse: (2^(b-1)+1,) float32  -- MSE-stage boundaries
        Pi: (d, d) float32  -- rotation matrix
        S: (d, d) float32  -- QJL projection matrix
        key_bits: int  -- total bits per coordinate (>= 2)

    Returns:
        mse_packed: (..., packed_d) uint8  -- MSE indices
        qjl_packed: (..., d//8) uint8  -- packed QJL signs
        residual_norms: (...,) float  -- residual L2 norms
        norms: (...,) float  -- original L2 norms
        mse_bits_effective: int
    """
    mse_bits = key_bits - 1

    # Stage 1: MSE
    packed_mse, norms = quantize_keys_mse(x, centroids_mse, boundaries_mse, Pi, mse_bits)

    # Reconstruct
    x_mse = dequantize_keys_mse(packed_mse, norms, centroids_mse, Pi, mse_bits, x.shape[-1])

    # Residual
    residual = x - x_mse
    residual_norms = residual.norm(dim=-1)

    # Stage 2: QJL
    projected = torch.matmul(residual.float(), S.T)
    packed_qjl = pack_qjl_signs(projected)

    return packed_mse, packed_qjl, residual_norms, norms, mse_bits


def dequantize_keys_prod(mse_packed, qjl_packed, norms, residual_norms,
                          centroids_mse, Pi, S, mse_bits, d):
    """Dequantize keys from TurboQuant Prod representation."""
    x_mse = dequantize_keys_mse(mse_packed, norms, centroids_mse, Pi, mse_bits, d)

    signs = unpack_qjl_signs(qjl_packed, d)
    x_qjl = torch.matmul(signs, S)
    qjl_scale = math.sqrt(math.pi / 2.0) / d
    x_qjl = x_qjl * (qjl_scale * residual_norms.unsqueeze(-1))

    return x_mse + x_qjl


# ---------------------------------------------------------------------------
# Value quantization: group asymmetric quantization
# ---------------------------------------------------------------------------

def quantize_values(v, bits=2, group_size=32):
    """Quantize value vectors using per-group asymmetric min-max.

    Args:
        v: (..., d) float  -- value vectors
        bits: int (2 or 4)
        group_size: int

    Returns:
        data: (..., packed_d) uint8  -- bit-packed quantized values
        scales: (..., n_groups) float
        zeros: (..., n_groups) float
        bits: int
    """
    orig_shape = v.shape
    d = orig_shape[-1]
    n_groups = d // group_size
    assert d % group_size == 0

    v_grouped = v.reshape(*orig_shape[:-1], n_groups, group_size)

    v_min = v_grouped.min(dim=-1, keepdim=True).values
    v_max = v_grouped.max(dim=-1, keepdim=True).values

    n_levels = 2**bits - 1
    scale = (v_max - v_min) / n_levels
    scale = scale.clamp(min=1e-10)
    zero = v_min

    v_q = ((v_grouped - zero) / scale).round().clamp(0, n_levels).to(torch.uint8)
    v_q_flat = v_q.reshape(*orig_shape[:-1], d)

    # Bit-pack
    if bits == 2:
        assert d % 4 == 0
        v_4 = v_q_flat.reshape(*orig_shape[:-1], d // 4, 4)
        packed = v_4[..., 0] | (v_4[..., 1] << 2) | (v_4[..., 2] << 4) | (v_4[..., 3] << 6)
        out_data = packed
    elif bits == 4:
        assert d % 2 == 0
        v_2 = v_q_flat.reshape(*orig_shape[:-1], d // 2, 2)
        packed = v_2[..., 0] | (v_2[..., 1] << 4)
        out_data = packed
    else:
        out_data = v_q_flat

    return out_data, scale.squeeze(-1), zero.squeeze(-1), bits


def _unpack_value_data(data, bits, d):
    """Unpack bit-packed value data to per-element uint8."""
    if bits == 2:
        v0 = data & 0x03
        v1 = (data >> 2) & 0x03
        v2 = (data >> 4) & 0x03
        v3 = (data >> 6) & 0x03
        unpacked = torch.stack([v0, v1, v2, v3], dim=-1)
        return unpacked.reshape(*data.shape[:-1], data.shape[-1] * 4)[..., :d]
    elif bits == 4:
        v0 = data & 0x0F
        v1 = (data >> 4) & 0x0F
        unpacked = torch.stack([v0, v1], dim=-1)
        return unpacked.reshape(*data.shape[:-1], data.shape[-1] * 2)[..., :d]
    return data


def dequantize_values(data, scales, zeros, bits, group_size):
    """Dequantize value vectors from group-quantized format.

    Args:
        data: (..., packed_d) uint8  -- packed quantized values
        scales: (..., n_groups) float
        zeros: (..., n_groups) float
        bits: int
        group_size: int

    Returns:
        v: (..., d) float  -- dequantized values
    """
    batch_shape = data.shape[:-1]
    packed_d = data.shape[-1]

    if bits == 2:
        d = packed_d * 4
    elif bits == 4:
        d = packed_d * 2
    else:
        d = packed_d

    n_groups = d // group_size

    v_flat = _unpack_value_data(data, bits, d).float()
    v_grouped = v_flat.reshape(*batch_shape, n_groups, group_size)
    scales_expanded = scales.unsqueeze(-1)
    zeros_expanded = zeros.unsqueeze(-1)

    v = v_grouped * scales_expanded + zeros_expanded
    return v.reshape(*batch_shape, d)


# ---------------------------------------------------------------------------
# Reference attention score (MSE + QJL, PyTorch)
# ---------------------------------------------------------------------------

def reference_attention_score(
    query,             # (BH, D) float
    Pi,                # (D, D)
    S,                 # (D, D)
    centroids_mse,     # (2^(b-1),)
    mse_packed,        # (BH, N, packed_d) uint8
    qjl_signs,         # (BH, N, D//8) uint8
    norms,             # (BH, N) float
    residual_norms,    # (BH, N) float
    mse_bits,          # int
    qjl_scale,         # float
    d,                 # int
):
    """Compute TurboQuant attention scores in pure PyTorch.

    Returns: (BH, N) float32  -- raw logits (before softmax scaling)
    """
    BH, D = query.shape
    N = mse_packed.shape[1]

    q_rot = rotate_forward(query.float(), Pi)
    q_sketched = rotate_forward(query.float(), S)

    # MSE contribution: norm * sum_j q_rot[j] * centroid[indices[j]]
    indices = unpack_indices(mse_packed, mse_bits, d)
    centroids_hat = centroids_mse[indices]       # (BH, N, d)
    scores_mse = (q_rot.unsqueeze(1) * centroids_hat).sum(dim=-1)  # (BH, N)
    scores_mse = scores_mse * norms

    # QJL contribution: qjl_scale * res_norms * sum_j q_sketched[j] * sign[j]
    signs = unpack_qjl_signs(qjl_signs, d)        # (BH, N, d)
    scores_qjl = (q_sketched.unsqueeze(1) * signs).sum(dim=-1)  # (BH, N)
    scores_qjl = scores_qjl * (qjl_scale * residual_norms)

    return scores_mse + scores_qjl


# ---------------------------------------------------------------------------
# Reference fused decode attention
# ---------------------------------------------------------------------------

def reference_fused_decode(
    query,             # (BH, D) float
    Pi,                # (D, D)
    S,                 # (D, D)
    centroids_mse,     # (2^(b-1),)
    mse_packed,        # (BH, N, packed_d) uint8
    qjl_signs,         # (BH, N, D//8) uint8
    norms,             # (BH, N) float
    residual_norms,    # (BH, N) float
    v_data,            # (BH, N, packed_d_v) uint8  -- packed value data
    v_scales,          # (BH, N, n_groups) float
    v_zeros,           # (BH, N, n_groups) float
    v_bits,            # int (2 or 4)
    mse_bits,          # int
    qjl_scale,         # float
    sm_scale,          # float  -- 1/sqrt(d)
    d,                 # int
    group_size=32,
):
    """Reference implementation of fused TurboQuant decode attention.

    Computes softmax(scores/sqrt(d)) @ values in one PyTorch expression.
    Returns: (BH, D) float  -- attention output
    """
    scores = reference_attention_score(
        query, Pi, S, centroids_mse,
        mse_packed, qjl_signs, norms, residual_norms,
        mse_bits, qjl_scale, d,
    )

    weights = F.softmax(scores * sm_scale, dim=-1)

    v_dequant = dequantize_values(v_data, v_scales, v_zeros, v_bits, group_size)

    out = torch.bmm(weights.unsqueeze(1), v_dequant.float()).squeeze(1)
    return out


# ---------------------------------------------------------------------------
# Helper: generate full test data (quantized keys + values)
# ---------------------------------------------------------------------------

def make_test_data(batch_size, num_heads, num_tokens, head_dim,
                    key_bits=3, value_bits=2, group_size=32,
                    device="cuda", dtype=torch.float16, seed=0):
    """Generate test keys, queries, values and construct TurboQuant quantization data.

    Returns a dict with all tensors needed by the fused kernels and reference.
    """
    torch.manual_seed(seed)
    d = head_dim
    BH = batch_size * num_heads

    # Generate random keys and values
    keys = torch.randn(batch_size, num_heads, num_tokens, head_dim, dtype=dtype, device=device)
    values = torch.randn(batch_size, num_heads, num_tokens, head_dim, dtype=dtype, device=device)
    query = torch.randn(batch_size, num_heads, head_dim, dtype=dtype, device=device)

    # Generate rotation matrices
    Pi = generate_rotation_matrix(d, device, seed=42)
    S = generate_qjl_matrix(d, device, seed=12345)

    mse_bits = key_bits - 1
    centroids, boundaries = get_codebook(d, mse_bits, device)

    qjl_scale = math.sqrt(math.pi / 2.0) / d
    sm_scale = 1.0 / math.sqrt(d)

    # Flatten batch and head dims for keys/values
    keys_flat = keys.reshape(BH, num_tokens, d)
    values_flat = values.reshape(BH, num_tokens, d)
    query_flat = query.reshape(BH, d)

    # Quantize keys with TurboQuant Prod
    mse_packed, qjl_packed, res_norms, norms, _ = quantize_keys_prod(
        keys_flat, centroids, boundaries, Pi, S, key_bits,
    )

    # Quantize values
    v_packed, v_scales, v_zeros, _ = quantize_values(values_flat, bits=value_bits, group_size=group_size)

    # Unpack values for the fused kernel (which expects per-element uint8)
    v_unpacked = _unpack_value_data(v_packed, value_bits, d)

    return {
        "query": query_flat,
        "Pi": Pi,
        "S": S,
        "centroids": centroids,
        "mse_packed": mse_packed,          # (BH, N, packed_d) uint8
        "qjl_signs": qjl_packed,           # (BH, N, d//8) uint8
        "norms": norms,                    # (BH, N) float
        "residual_norms": res_norms,       # (BH, N) float
        "v_packed": v_packed,              # (BH, N, packed_d_v) uint8
        "v_scales": v_scales,              # (BH, N, n_groups) float
        "v_zeros": v_zeros,                # (BH, N, n_groups) float
        "v_unpacked": v_unpacked,          # (BH, N, d) uint8  (for fused kernel)
        "v_bits": value_bits,
        "mse_bits": mse_bits,
        "qjl_scale": qjl_scale,
        "sm_scale": sm_scale,
        "head_dim": d,
        "group_size": group_size,
        "batch_size": batch_size,
        "num_heads": num_heads,
        "num_tokens": num_tokens,
    }
