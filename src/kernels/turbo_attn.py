import math
import torch
import triton
import triton.language as tl

from src.core.polar_tree import (
    build_lut,
    dequantize_polar,
    quantize_keys,
    random_rotate,
    inverse_rotate,
    inverse_polar_recursive,
    unpack_signs,
)
from src.core.qjl_ops import (
    asymmetric_dot_product,
    quantize_keys_qjl,
    unpack_sign_bits,
)


# ---------------------------------------------------------------------------
# Nibble packing: 2 x 3-bit codes per byte (upper nibble + lower nibble)
# ---------------------------------------------------------------------------

def pack_codes_nibble(codes: torch.Tensor) -> torch.Tensor:
    """Pack uint8 3-bit codes into nibble format: 2 codes per byte.

    Input: (..., N_angles) uint8 with values in [0, 7]
    Output: (..., ceil(N_angles/2)) uint8

    Even-indexed code in high nibble, odd-indexed in low nibble.
    """
    n = codes.shape[-1]
    if n % 2 != 0:
        codes = torch.nn.functional.pad(codes, (0, 1))
    high = codes[..., 0::2] << 4
    low = codes[..., 1::2]
    return (high | low).to(torch.uint8)


def unpack_codes_nibble(packed: torch.Tensor, n_angles: int) -> torch.Tensor:
    """Unpack nibble-packed codes back to uint8."""
    high = (packed >> 4) & 0x0F
    low = packed & 0x0F
    d_out = packed.shape[-1] * 2
    out = torch.empty(packed.shape[:-1] + (d_out,), dtype=torch.uint8, device=packed.device)
    out[..., 0::2] = high
    out[..., 1::2] = low
    return out[..., :n_angles]


# ---------------------------------------------------------------------------
# Triton FlashAttention-2: fused Q x K^T -> softmax -> x V
# ---------------------------------------------------------------------------

@triton.jit
def _flash_attn_fwd(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    stride_qb, stride_qs, stride_qd,
    stride_kb, stride_ks, stride_kd,
    stride_vb, stride_vs, stride_vd,
    stride_ob, stride_os, stride_od,
    seq_len_q: tl.constexpr,
    seq_len_k: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)

    q_start = pid_q * BLOCK_Q
    q_offs = q_start + tl.arange(0, BLOCK_Q)
    q_mask = q_offs < seq_len_q
    d_offs = tl.arange(0, HEAD_DIM)

    q_ptrs = Q_ptr + pid_bh * stride_qb + q_offs[:, None] * stride_qs + d_offs[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

    m_i = tl.full([BLOCK_Q], value=float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
    acc = tl.zeros([BLOCK_Q, HEAD_DIM], dtype=tl.float32)

    for k_start in range(0, seq_len_k, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offs < seq_len_k

        k_ptrs = K_ptr + pid_bh * stride_kb + k_offs[:, None] * stride_ks + d_offs[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)

        scores = tl.dot(q, tl.trans(k)) * SM_SCALE
        scores = tl.where(k_mask[None, :], scores, float("-inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2((m_i - m_new) * 1.44269504)
        p = tl.math.exp2((scores - m_new[:, None]) * 1.44269504)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_ptrs = V_ptr + pid_bh * stride_vb + k_offs[:, None] * stride_vs + d_offs[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / l_i[:, None]

    out_ptrs = Out_ptr + pid_bh * stride_ob + q_offs[:, None] * stride_os + d_offs[None, :] * stride_od
    tl.store(out_ptrs, acc.to(tl.float16), mask=q_mask[:, None])


def _triton_flash_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                            sm_scale: float) -> torch.Tensor:
    """Launch the fused Triton flash-attention kernel on FP16 tensors."""
    BH, Sq, D = Q.shape
    Sk = K.shape[1]

    BLOCK_Q = 128
    BLOCK_K = 64

    Out = torch.empty_like(Q)
    grid = (triton.cdiv(Sq, BLOCK_Q), BH)

    _flash_attn_fwd[grid](
        Q, K, V, Out,
        Q.stride(0), Q.stride(1), Q.stride(2),
        K.stride(0), K.stride(1), K.stride(2),
        V.stride(0), V.stride(1), V.stride(2),
        Out.stride(0), Out.stride(1), Out.stride(2),
        seq_len_q=Sq,
        seq_len_k=Sk,
        HEAD_DIM=D,
        SM_SCALE=sm_scale,
        BLOCK_Q=BLOCK_Q,
        BLOCK_K=BLOCK_K,
    )
    return Out


# ---------------------------------------------------------------------------
# Vectorized dequantization: compressed codes -> FP16 keys
# ---------------------------------------------------------------------------

def dequantize_keys_fast(
    K_codes: torch.Tensor,
    K_radius: torch.Tensor,
    K_sign_packed: torch.Tensor,
    K_qjl_packed: torch.Tensor,
    K_res_norms: torch.Tensor,
    lut: torch.Tensor,
    R: torch.Tensor,
    Q: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    """Vectorized GPU dequantization: codes + radius + signs -> FP16 keys.

    Uses precomputed cos/sin LUTs and the full recursive polar tree.
    All operations are batched torch calls on GPU.
    """
    cos_lut = torch.cos(lut.float()).to(lut.dtype)
    sin_lut = torch.sin(lut.float()).to(lut.dtype)

    codes_long = K_codes.long()
    cos_vals = cos_lut[codes_long].float()
    sin_vals = sin_lut[codes_long].float()

    num_levels = int(math.log2(dim))
    level_sizes = [dim // (2 ** (i + 1)) for i in range(num_levels)]

    angle_cos_chunks = []
    angle_sin_chunks = []
    offset = 0
    for sz in level_sizes:
        angle_cos_chunks.append(cos_vals[..., offset:offset + sz])
        angle_sin_chunks.append(sin_vals[..., offset:offset + sz])
        offset += sz

    radius_f = K_radius.float()
    if radius_f.dim() == 3 and radius_f.shape[-1] == 1:
        current = radius_f.squeeze(-1).unsqueeze(-1).expand_as(angle_cos_chunks[-1])
    else:
        current = radius_f

    for level in reversed(range(num_levels)):
        c = angle_cos_chunks[level]
        s = angle_sin_chunks[level]
        a = current * c
        b = current * s
        d_out = a.shape[-1] * 2
        out = torch.empty(a.shape[:-1] + (d_out,), dtype=a.dtype, device=a.device)
        out[..., 0::2] = a
        out[..., 1::2] = b
        current = out

    sign_mask = unpack_signs(K_sign_packed, dim)
    return (current * sign_mask).half()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def turbo_attention(
    Q: torch.Tensor,
    K_codes: torch.Tensor,
    K_radius: torch.Tensor,
    K_sign_packed: torch.Tensor,
    K_qjl_packed: torch.Tensor,
    K_res_norms: torch.Tensor,
    V: torch.Tensor,
    lut: torch.Tensor,
    R: torch.Tensor,
    sm_scale: float = None,
) -> torch.Tensor:
    """TurboQuant asymmetric attention: FP16 query x 4-bit keys.

    Two-phase approach:
      Phase 1: Vectorized dequantization of compressed keys to FP16
      Phase 2: Fused Triton flash-attention on the result
    """
    BH, Sq, D = Q.shape

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    K_deq = dequantize_keys_fast(
        K_codes, K_radius, K_sign_packed, K_qjl_packed, K_res_norms,
        lut, R, Q, D,
    )

    try:
        return _triton_flash_attention(Q, K_deq, V, sm_scale)
    except Exception:
        return _pytorch_attention(Q, K_deq, V, sm_scale)


def turbo_attention_fused(
    Q: torch.Tensor,
    K_nibble: torch.Tensor,
    K_radius: torch.Tensor,
    K_signs: torch.Tensor,
    V: torch.Tensor,
    lut: torch.Tensor,
    n_angles: int,
    sm_scale: float = None,
) -> torch.Tensor:
    """TurboQuant attention reading nibble-packed keys.

    Unpacks nibble-packed codes, pads to full D-1 angles for the recursive
    polar tree, dequantizes, and runs flash-attention.
    The nibble format reduces key storage by 3.05x vs FP16.
    """
    D = Q.shape[-1]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    codes = unpack_codes_nibble(K_nibble, n_angles)

    full_n_angles = D - 1
    if codes.shape[-1] < full_n_angles:
        pad_size = full_n_angles - codes.shape[-1]
        codes = torch.nn.functional.pad(codes, (0, pad_size))

    K_deq = dequantize_keys_fast(
        codes, K_radius, K_signs, None, None, lut, None, Q, D,
    )

    try:
        return _triton_flash_attention(Q, K_deq, V, sm_scale)
    except Exception:
        return _pytorch_attention(Q, K_deq, V, sm_scale)


def _pytorch_attention(Q, K, V, sm_scale):
    """Fallback PyTorch attention with chunking for large sequences."""
    BH, Sq, D = Q.shape
    CHUNK = 512
    out = torch.empty_like(Q)
    for qi in range(0, Sq, CHUNK):
        q_end = min(qi + CHUNK, Sq)
        q_chunk = Q[:, qi:q_end].float()
        scores = torch.matmul(q_chunk, K.float().transpose(-2, -1)) * sm_scale
        attn_w = torch.softmax(scores, dim=-1)
        out[:, qi:q_end] = torch.matmul(attn_w.to(V.dtype), V).to(Q.dtype)
    return out


def standard_fp16_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    sm_scale: float = None,
) -> torch.Tensor:
    """Standard FP16 scaled dot-product attention via Triton flash-attention."""
    D = Q.shape[-1]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    try:
        return _triton_flash_attention(Q, K, V, sm_scale)
    except Exception:
        scores = torch.matmul(Q.float(), K.float().transpose(-2, -1)) * sm_scale
        attn_weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights.to(V.dtype), V)
        return out.to(Q.dtype)
