import math
import torch
import torch.nn.functional as F


def _next_power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length()


def fast_walsh_hadamard_transform(x: torch.Tensor) -> torch.Tensor:
    """In-place Fast Walsh-Hadamard Transform on the last dimension.

    Requires the last dimension to be a power of two.
    Operates in O(N log N) with the butterfly pattern.
    """
    d = x.shape[-1]
    assert d > 0 and (d & (d - 1)) == 0, "last dim must be a power of two"

    h = 1
    while h < d:
        shape = x.shape[:-1] + (d // (2 * h), 2, h)
        xr = x.view(shape)
        a = xr[..., 0, :].clone()
        b = xr[..., 1, :].clone()
        xr[..., 0, :] = a + b
        xr[..., 1, :] = a - b
        x = xr.view(x.shape[:-1] + (d,))
        h *= 2

    x = x / math.sqrt(d)
    return x


def random_rotate(x: torch.Tensor, seed: int = 42) -> torch.Tensor:
    """Apply D * H rotation to sphericalize input vectors.

    D is a diagonal matrix of random +1/-1 signs (seeded).
    H is the Walsh-Hadamard transform.
    If the last dimension is not a power of two, zero-pad first.
    """
    orig_dim = x.shape[-1]
    padded_dim = _next_power_of_two(orig_dim)

    if padded_dim != orig_dim:
        x = F.pad(x, (0, padded_dim - orig_dim))

    gen = torch.Generator(device=x.device)
    gen.manual_seed(seed)
    signs = torch.randint(0, 2, (padded_dim,), generator=gen, device=x.device, dtype=x.dtype) * 2 - 1
    x = x * signs

    x = fast_walsh_hadamard_transform(x)
    return x


def inverse_rotate(x: torch.Tensor, orig_dim: int, seed: int = 42) -> torch.Tensor:
    """Invert the D * H rotation. FWHT is its own inverse (up to scaling)."""
    x = fast_walsh_hadamard_transform(x)

    gen = torch.Generator(device=x.device)
    gen.manual_seed(seed)
    signs = torch.randint(0, 2, (x.shape[-1],), generator=gen, device=x.device, dtype=x.dtype) * 2 - 1
    x = x * signs

    if x.shape[-1] != orig_dim:
        x = x[..., :orig_dim]
    return x


def polar_recursive(x: torch.Tensor):
    """Convert Cartesian vectors to recursive polar coordinates.

    Operates on absolute values so all angles lie in [0, pi/2].
    Component signs are preserved separately.

    Takes tensors of shape (..., D) where D is a power of 2.
    Returns:
        angles: tensor of shape (..., D-1) in [0, pi/2]
        radius: tensor of shape (..., 1) -- the single final radius
        sign_mask: tensor of shape (..., D) -- original signs (+1/-1)
    """
    sign_mask = torch.sign(x)
    sign_mask = torch.where(sign_mask == 0, torch.ones_like(sign_mask), sign_mask)
    x_abs = x.abs()

    d = x_abs.shape[-1]
    assert d > 0 and (d & (d - 1)) == 0, "last dim must be a power of two"

    all_angles = []
    current = x_abs

    while current.shape[-1] > 1:
        a = current[..., 0::2]
        b = current[..., 1::2]
        r = torch.sqrt(a * a + b * b).clamp(min=1e-12)
        theta = torch.atan2(b, a)
        all_angles.append(theta)
        current = r

    radius = current
    angles = torch.cat(all_angles, dim=-1)
    return angles, radius, sign_mask


def inverse_polar_recursive(angles: torch.Tensor, radius: torch.Tensor, dim: int,
                            sign_mask: torch.Tensor = None) -> torch.Tensor:
    """Reconstruct Cartesian vectors from recursive polar representation.

    Inverts polar_recursive: walks the tree bottom-up, expanding radius into
    pairs using the stored angles at each level. If sign_mask is provided,
    applies original signs to recover signed values.
    """
    num_levels = int(math.log2(dim))
    level_sizes = [dim // (2 ** (i + 1)) for i in range(num_levels)]

    angle_chunks = []
    offset = 0
    for sz in level_sizes:
        angle_chunks.append(angles[..., offset:offset + sz])
        offset += sz

    current = radius
    for level in reversed(range(num_levels)):
        theta = angle_chunks[level]
        a = current * torch.cos(theta)
        b = current * torch.sin(theta)
        d_out = a.shape[-1] * 2
        out = torch.zeros(a.shape[:-1] + (d_out,), dtype=a.dtype, device=a.device)
        out[..., 0::2] = a
        out[..., 1::2] = b
        current = out

    if sign_mask is not None:
        current = current * sign_mask

    return current


def build_lut(bits: int = 3, device: torch.device = None) -> torch.Tensor:
    """Build a fixed uniform lookup table for angle centroids.

    Maps [0, pi/2] into 2^bits uniform bins, returning the centroid of each bin
    as a float16 tensor suitable for loading into GPU shared memory.
    """
    n_levels = 1 << bits
    half_pi = math.pi / 2.0
    step = half_pi / n_levels
    centroids = torch.tensor(
        [(i + 0.5) * step for i in range(n_levels)],
        dtype=torch.float16,
        device=device,
    )
    return centroids


def quantize_angles(angles: torch.Tensor, bits: int = 3) -> torch.Tensor:
    """Quantize angles to a fixed uniform grid on [0, pi/2].

    After taking absolute values, all angles from atan2(|b|, |a|) lie in [0, pi/2].
    Returns uint8 codes in [0, 2^bits - 1].
    """
    n_levels = 1 << bits
    half_pi = math.pi / 2.0

    clamped = angles.clamp(0.0, half_pi - 1e-7)
    codes = (clamped / half_pi * n_levels).floor().to(torch.uint8)
    codes = codes.clamp(max=n_levels - 1)
    return codes


def pack_signs(sign_mask: torch.Tensor) -> torch.Tensor:
    """Pack per-element sign bits (+1/-1) into uint8, 8 signs per byte."""
    bits = (sign_mask > 0).to(torch.uint8)
    d = bits.shape[-1]
    pad_needed = (8 - d % 8) % 8
    if pad_needed > 0:
        bits = F.pad(bits, (0, pad_needed))

    leading = bits.shape[:-1]
    packed_d = bits.shape[-1] // 8
    bits_r = bits.view(*leading, packed_d, 8)
    weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=bits.device)
    packed = (bits_r * weights).sum(dim=-1).to(torch.uint8)
    return packed


def unpack_signs(packed: torch.Tensor, dim: int, device: torch.device = None) -> torch.Tensor:
    """Unpack uint8-packed sign bits back to +1/-1 float tensor."""
    leading = packed.shape[:-1]
    packed_d = packed.shape[-1]

    expanded = packed.unsqueeze(-1).to(torch.int16)
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.int16)
    bits = ((expanded >> shifts) & 1).to(torch.float32)
    bits = bits.view(*leading, packed_d * 8)
    bits = bits[..., :dim]
    return bits * 2.0 - 1.0


def dequantize_polar(
    codes: torch.Tensor,
    radius: torch.Tensor,
    lut: torch.Tensor,
    dim: int,
    sign_mask: torch.Tensor = None,
) -> torch.Tensor:
    """Reconstruct approximate Cartesian vectors from quantized polar codes.

    Uses the LUT to map uint8 codes back to angle centroids, then inverts the
    recursive polar tree. Applies sign_mask if provided.
    """
    angles_approx = lut[codes.long()].to(radius.dtype)
    return inverse_polar_recursive(angles_approx, radius, dim, sign_mask=sign_mask)


def quantize_keys(
    keys: torch.Tensor,
    bits: int = 3,
    rotation_seed: int = 42,
):
    """Full PolarQuant pipeline: rotate -> abs + signs -> polar -> quantize.

    Args:
        keys: (..., dim) fp16/fp32 key vectors
        bits: quantization bits for angles (default 3)
        rotation_seed: seed for the FWHT random rotation

    Returns:
        codes: (..., padded_dim-1) uint8 angle codes
        radius: (..., 1) float16 radii
        sign_packed: (..., padded_dim//8) uint8 packed component signs
        lut: (8,) float16 angle centroids
        padded_dim: the (possibly padded) dimension used
    """
    keys_f32 = keys.float()
    rotated = random_rotate(keys_f32, seed=rotation_seed)
    padded_dim = rotated.shape[-1]

    angles, radius, sign_mask = polar_recursive(rotated)
    codes = quantize_angles(angles, bits=bits)
    sign_packed = pack_signs(sign_mask)
    lut = build_lut(bits=bits, device=keys.device)

    return codes, radius.to(torch.float16), sign_packed, lut, padded_dim
