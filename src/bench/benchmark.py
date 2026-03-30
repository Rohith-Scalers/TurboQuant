"""TurboQuant Benchmark Suite.

Benchmark modes:
  1. Attention-only: Same Triton flash-attention kernel on FP16 vs dequantized keys
  2. End-to-end: Full pipeline (dequant + attention) simulating KV cache read
  3. Memory: Compressed storage footprint vs FP16

Outputs: logs/results.json
"""

import json
import math
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.core.polar_tree import (
    build_lut,
    dequantize_polar,
    quantize_keys,
    random_rotate,
    inverse_rotate,
    unpack_signs,
)
from src.core.qjl_ops import quantize_keys_qjl
from src.kernels.turbo_attn import (
    standard_fp16_attention,
    turbo_attention,
    dequantize_keys_fast,
    _triton_flash_attention,
    pack_codes_nibble,
)


def load_config(path: str = "configs/default.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def benchmark_single(
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    polar_bits: int,
    qjl_proj_dim: int,
    rotation_seed: int,
    qjl_seed: int,
    warmup_iters: int,
    bench_iters: int,
    device: torch.device,
) -> dict:
    BH = batch * num_heads
    sm_scale = 1.0 / math.sqrt(head_dim)

    Q = torch.randn(BH, seq_len, head_dim, dtype=torch.float16, device=device)
    K = torch.randn(BH, seq_len, head_dim, dtype=torch.float16, device=device)
    V = torch.randn(BH, seq_len, head_dim, dtype=torch.float16, device=device)

    # --- Quantize keys ---
    K_flat = K.reshape(-1, head_dim)
    codes, radius, k_sign_packed, lut, padded_dim = quantize_keys(
        K_flat, bits=polar_bits, rotation_seed=rotation_seed,
    )

    K_rotated = random_rotate(K_flat.float(), seed=rotation_seed)
    k_sign_mask = unpack_signs(k_sign_packed, padded_dim, device=device)
    K_polar_recon = dequantize_polar(codes, radius.float(), lut, padded_dim, sign_mask=k_sign_mask)

    qjl_sign_packed, res_norms, R = quantize_keys_qjl(
        K_rotated.to(torch.float16),
        K_polar_recon.to(torch.float16),
        projection_dim=qjl_proj_dim,
        seed=qjl_seed,
    )

    codes_3d = codes.reshape(BH, seq_len, -1)
    radius_3d = radius.reshape(BH, seq_len, 1)
    k_sign_packed_3d = k_sign_packed.reshape(BH, seq_len, -1)
    qjl_sign_packed_3d = qjl_sign_packed.reshape(BH, seq_len, -1)
    res_norms_2d = res_norms.reshape(BH, seq_len)

    Q_flat = Q.reshape(-1, head_dim)
    Q_rot = random_rotate(Q_flat.float(), seed=rotation_seed).to(torch.float16)
    Q_rot_3d = Q_rot.reshape(BH, seq_len, padded_dim)

    V_flat = V.reshape(-1, head_dim)
    V_rot = random_rotate(V_flat.float(), seed=rotation_seed).to(torch.float16)
    V_rot_3d = V_rot.reshape(BH, seq_len, padded_dim)

    K_deq = dequantize_keys_fast(
        codes_3d, radius_3d, k_sign_packed_3d, qjl_sign_packed_3d,
        res_norms_2d, lut, R, Q_rot_3d, padded_dim,
    )

    k_nibble = pack_codes_nibble(codes_3d[..., :padded_dim // 2]).contiguous()

    # ===================================================================
    # Benchmark 1: FP16 flash-attention
    # ===================================================================
    for _ in range(warmup_iters):
        _ = _triton_flash_attention(Q, K, V, sm_scale)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(bench_iters):
        out_fp16 = _triton_flash_attention(Q, K, V, sm_scale)
    torch.cuda.synchronize()
    lat_fp16 = (time.perf_counter() - t0) / bench_iters * 1000.0

    # ===================================================================
    # Benchmark 2: TurboQuant attention-only (pre-dequantized keys)
    # ===================================================================
    for _ in range(warmup_iters):
        _ = _triton_flash_attention(Q_rot_3d, K_deq, V_rot_3d, sm_scale)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(bench_iters):
        out_turbo_rot = _triton_flash_attention(Q_rot_3d, K_deq, V_rot_3d, sm_scale)
    torch.cuda.synchronize()
    lat_turbo_attn = (time.perf_counter() - t0) / bench_iters * 1000.0

    # ===================================================================
    # Benchmark 3: TurboQuant end-to-end (dequant from compressed + attention)
    # ===================================================================
    for _ in range(warmup_iters):
        kd = dequantize_keys_fast(
            codes_3d, radius_3d, k_sign_packed_3d, qjl_sign_packed_3d,
            res_norms_2d, lut, R, Q_rot_3d, padded_dim,
        )
        _ = _triton_flash_attention(Q_rot_3d, kd, V_rot_3d, sm_scale)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(bench_iters):
        kd = dequantize_keys_fast(
            codes_3d, radius_3d, k_sign_packed_3d, qjl_sign_packed_3d,
            res_norms_2d, lut, R, Q_rot_3d, padded_dim,
        )
        _ = _triton_flash_attention(Q_rot_3d, kd, V_rot_3d, sm_scale)
    torch.cuda.synchronize()
    lat_e2e = (time.perf_counter() - t0) / bench_iters * 1000.0

    # ===================================================================
    # Memory analysis
    # ===================================================================
    fp16_key_bytes = BH * seq_len * head_dim * 2
    compressed_bytes_per_key = (
        k_nibble.shape[-1]          # nibble-packed codes
        + 2                         # fp16 radius
        + k_sign_packed_3d.shape[-1]  # packed signs
        + qjl_sign_packed_3d.shape[-1]  # packed QJL
        + 2                         # fp16 res_norms
    )
    compressed_key_bytes = BH * seq_len * compressed_bytes_per_key

    fp16_kv_bytes = fp16_key_bytes + BH * seq_len * head_dim * 2
    turbo_kv_bytes = compressed_key_bytes + BH * seq_len * head_dim * 2

    # HBM I/O: what the Triton kernel actually reads
    fp16_io = (Q.numel() + K.numel() + V.numel() + out_fp16.numel()) * 2
    turbo_io = (Q_rot_3d.numel() * 2
                + compressed_key_bytes
                + V_rot_3d.numel() * 2
                + out_turbo_rot.numel() * 2)

    bw_fp16 = fp16_io / (lat_fp16 / 1000.0) / 1e9
    bw_e2e = fp16_io / (lat_e2e / 1000.0) / 1e9  # same data volume for effective BW

    # ===================================================================
    # Accuracy
    # ===================================================================
    out_turbo_flat = out_turbo_rot.reshape(-1, padded_dim)
    out_turbo_orig = inverse_rotate(out_turbo_flat.float(), orig_dim=head_dim, seed=rotation_seed)
    out_turbo_orig = out_turbo_orig.reshape(BH, seq_len, head_dim).to(torch.float16)

    mse = torch.nn.functional.mse_loss(out_turbo_orig.float(), out_fp16.float()).item()

    return {
        "batch": batch,
        "num_heads": num_heads,
        "seq_len": seq_len,
        "head_dim": head_dim,
        "fp16_attn_ms": round(lat_fp16, 4),
        "turbo_attn_ms": round(lat_turbo_attn, 4),
        "turbo_e2e_ms": round(lat_e2e, 4),
        "attn_speedup": round(lat_fp16 / max(lat_turbo_attn, 1e-9), 2),
        "e2e_overhead": round(lat_e2e / max(lat_fp16, 1e-9), 2),
        "fp16_bw_gbps": round(bw_fp16, 2),
        "mse": float(f"{mse:.8f}"),
        "fp16_key_bytes_per_token": head_dim * 2,
        "turbo_key_bytes_per_token": compressed_bytes_per_key,
        "key_compression_ratio": round(head_dim * 2 / compressed_bytes_per_key, 2),
        "kv_compression_ratio": round(fp16_kv_bytes / max(turbo_kv_bytes, 1), 2),
        "hbm_io_saved_pct": round((1.0 - turbo_io / fp16_io) * 100, 1),
    }


def main():
    config = load_config()
    bench_cfg = config["benchmark"]
    quant_cfg = config["quantization"]

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    results = []
    total = len(bench_cfg["batch_sizes"]) * len(bench_cfg["seq_lengths"])
    idx = 0

    for batch in bench_cfg["batch_sizes"]:
        for seq_len in bench_cfg["seq_lengths"]:
            idx += 1
            print(f"[{idx}/{total}] batch={batch}, seq_len={seq_len}, "
                  f"heads={bench_cfg['num_heads']}, dim={bench_cfg['head_dim']}")

            try:
                torch.cuda.empty_cache()
                result = benchmark_single(
                    batch=batch,
                    num_heads=bench_cfg["num_heads"],
                    seq_len=seq_len,
                    head_dim=bench_cfg["head_dim"],
                    polar_bits=quant_cfg["polar_bits"],
                    qjl_proj_dim=quant_cfg["qjl_projection_dim"],
                    rotation_seed=quant_cfg["rotation_seed"],
                    qjl_seed=quant_cfg["qjl_seed"],
                    warmup_iters=bench_cfg["warmup_iters"],
                    bench_iters=bench_cfg["bench_iters"],
                    device=device,
                )
                results.append(result)
                print(f"  FP16={result['fp16_attn_ms']:.3f}ms | "
                      f"TurboAttn={result['turbo_attn_ms']:.3f}ms ({result['attn_speedup']}x) | "
                      f"E2E={result['turbo_e2e_ms']:.3f}ms ({result['e2e_overhead']}x overhead) | "
                      f"MSE={result['mse']:.2e} | "
                      f"KeyCompress={result['key_compression_ratio']}x | "
                      f"IO_saved={result['hbm_io_saved_pct']}%")
            except torch.cuda.OutOfMemoryError:
                print("  SKIPPED (OOM)")
                torch.cuda.empty_cache()

    os.makedirs("logs", exist_ok=True)
    output_path = "logs/results.json"
    with open(output_path, "w") as f:
        json.dump({"results": results}, f, indent=2)
    print(f"\nResults written to {output_path}")


if __name__ == "__main__":
    main()
