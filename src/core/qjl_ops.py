import math
import torch


def generate_projection_matrix(
    dim: int,
    m: int,
    seed: int = 137,
    device: torch.device = None,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Generate a random Gaussian projection matrix R of shape (m, dim).

    Normalized by 1/sqrt(m) so that E[||Rx||^2] = ||x||^2.
    Seeded for reproducibility -- query and key sides must share the same matrix.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    R = torch.randn(m, dim, generator=gen, dtype=torch.float32)
    R = R / math.sqrt(m)
    return R.to(dtype=dtype, device=device)


def extract_residual(
    x_original: torch.Tensor,
    x_reconstructed: torch.Tensor,
) -> torch.Tensor:
    """Compute the quantization residual e = x - x_hat."""
    return x_original - x_reconstructed


def quantize_residual_1bit(
    residual: torch.Tensor,
    R: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project residual and take sign for 1-bit quantization.

    Args:
        residual: (..., dim) residual vectors
        R: (m, dim) projection matrix

    Returns:
        sign_bits: (..., m // 8) packed int8 tensor, 8 signs per byte
        residual_norms: (...,) L2 norms of the residuals
    """
    residual_f32 = residual.float()
    R_f32 = R.float()

    projected = torch.matmul(residual_f32, R_f32.T)  # (..., m)
    signs = (projected >= 0).to(torch.uint8)  # (..., m), 0 or 1

    residual_norms = torch.norm(residual_f32, dim=-1)  # (...,)

    m = signs.shape[-1]
    pad_needed = (8 - m % 8) % 8
    if pad_needed > 0:
        signs = torch.nn.functional.pad(signs, (0, pad_needed))

    leading = signs.shape[:-1]
    packed_m = signs.shape[-1] // 8
    signs_reshaped = signs.view(*leading, packed_m, 8)

    weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=signs.device)
    packed = (signs_reshaped * weights).sum(dim=-1).to(torch.uint8)

    return packed, residual_norms


def unpack_sign_bits(packed: torch.Tensor, m: int) -> torch.Tensor:
    """Unpack int8-packed sign bits back to +1/-1 float tensor of shape (..., m)."""
    leading = packed.shape[:-1]
    packed_m = packed.shape[-1]

    packed_expanded = packed.unsqueeze(-1).to(torch.int16)
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.int16)
    bits = ((packed_expanded >> shifts) & 1).to(torch.float32)

    bits = bits.view(*leading, packed_m * 8)
    bits = bits[..., :m]

    return bits * 2.0 - 1.0  # map {0,1} -> {-1,+1}


def asymmetric_dot_product(
    q: torch.Tensor,
    k_polar_approx: torch.Tensor,
    sign_bits_packed: torch.Tensor,
    R: torch.Tensor,
    residual_norms: torch.Tensor,
) -> torch.Tensor:
    """Compute the asymmetric TurboQuant dot product estimator.

    score = <q, k_polar> + (||e|| / sqrt(m)) * sum_j (R_j^T q) * sign_j

    where the QJL correction uses the high-precision query projected through R,
    multiplied element-wise by the 1-bit signs, implementing conditional add/sub.

    Args:
        q: (..., Sq, dim) FP16 query vectors
        k_polar_approx: (..., Sk, dim) dequantized polar key approximations
        sign_bits_packed: (..., Sk, m//8) packed 1-bit QJL signs
        R: (m, dim) projection matrix
        residual_norms: (..., Sk) L2 norms of key residuals

    Returns:
        scores: (..., Sq, Sk) attention score estimates
    """
    q_f32 = q.float()
    k_polar_f32 = k_polar_approx.float()
    R_f32 = R.float()

    polar_scores = torch.matmul(q_f32, k_polar_f32.transpose(-2, -1))  # (..., Sq, Sk)

    m = R.shape[0]
    q_projected = torch.matmul(q_f32, R_f32.T)  # (..., Sq, m)

    signs = unpack_sign_bits(sign_bits_packed, m)  # (..., Sk, m)

    qjl_raw = torch.matmul(q_projected, signs.transpose(-2, -1))  # (..., Sq, Sk)

    scale = residual_norms / math.sqrt(m)  # (..., Sk)
    qjl_correction = qjl_raw * scale.unsqueeze(-2)

    return (polar_scores + qjl_correction).to(q.dtype)


def quantize_keys_qjl(
    keys_original: torch.Tensor,
    keys_polar_recon: torch.Tensor,
    projection_dim: int = 128,
    seed: int = 137,
):
    """Full QJL pipeline: extract residual -> project -> 1-bit quantize -> pack.

    Args:
        keys_original: (..., dim) original key vectors
        keys_polar_recon: (..., dim) polar-reconstructed approximations
        projection_dim: number of random projections m
        seed: RNG seed for projection matrix

    Returns:
        sign_bits_packed: (..., m//8) packed 1-bit signs
        residual_norms: (...,) per-key residual norms
        R: (m, dim) projection matrix (needed at attention time)
    """
    dim = keys_original.shape[-1]
    R = generate_projection_matrix(dim, projection_dim, seed=seed, device=keys_original.device)

    residual = extract_residual(keys_original.float(), keys_polar_recon.float())
    sign_bits_packed, residual_norms = quantize_residual_1bit(residual, R)

    return sign_bits_packed, residual_norms.to(torch.float16), R
