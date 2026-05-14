"""
BitNet 1.58-bit Triton kernel (2-bit packed operand version).

Weights are stored as `uint8` with 4 ternary values per byte:

    packed[n, p]  has bits laid out as  | v3 v3 | v2 v2 | v1 v1 | v0 v0 |
    where each 2-bit field v_i encodes the ternary value at unpacked
    K-position (4*p + i) via  stored = original + 1  (so -1 -> 0b00,
    0 -> 0b01, +1 -> 0b10).

That packing is 4x smaller in VRAM than the one-byte-per-value int8
layout and 8x smaller than the bf16 layout HuggingFace materialises
at forward time.

Fused operation:  y = dequant( int8_mm( quant(x), unpack(W_packed) ) )

Both the prefill GEMM (M >= 16, tensor cores) and decode GEMV (M == 1,
bandwidth bound) unpack inline inside the inner loop, so the full
(N, K) int8 weight tensor is never materialised.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Activation quantization (per-row / per-token, symmetric int8)
# ---------------------------------------------------------------------------

@triton.jit
def _act_quant_kernel(
    x_ptr, y_ptr, inv_scale_ptr,
    M, K,
    stride_xm, stride_xk,
    BLOCK_K: tl.constexpr,
):
    """Per-row symmetric int8 quantization, one program per row."""
    pid = tl.program_id(0)
    if pid >= M:
        return
    offs = tl.arange(0, BLOCK_K)

    absmax = 0.0
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        k_idx = k0 * BLOCK_K + offs
        mask = k_idx < K
        x = tl.load(x_ptr + pid * stride_xm + k_idx * stride_xk,
                    mask=mask, other=0.0).to(tl.float32)
        block_max = tl.max(tl.abs(x))
        absmax = tl.maximum(absmax, block_max)

    if absmax < 1e-5:
        absmax = 1e-5
    scale = 127.0 / absmax
    inv_scale = 1.0 / scale
    tl.store(inv_scale_ptr + pid, inv_scale)

    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        k_idx = k0 * BLOCK_K + offs
        mask = k_idx < K
        x = tl.load(x_ptr + pid * stride_xm + k_idx * stride_xk,
                    mask=mask, other=0.0).to(tl.float32)
        q = x * scale
        q = tl.extra.cuda.libdevice.round(q)
        q = tl.maximum(q, -128.0)
        q = tl.minimum(q, 127.0)
        tl.store(y_ptr + pid * K + k_idx, q.to(tl.int8), mask=mask)


def activation_quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric int8 quantisation identical to HF BitNet.ActQuant.
    Fused into a single Triton launch to avoid per-row kernel cascades.

    Returns `(x_int8, inv_scale_fp32)`, where `inv_scale = max(|x|) / 127`
    so that `x_fp == x_int8 * inv_scale` up to rounding.
    """
    assert x.is_cuda
    x = x.contiguous()
    M, K = x.shape
    y = torch.empty((M, K), device=x.device, dtype=torch.int8)
    inv_scale = torch.empty((M,), device=x.device, dtype=torch.float32)
    BLOCK_K = 1024 if K >= 1024 else triton.next_power_of_2(K)
    _act_quant_kernel[(M,)](
        x, y, inv_scale,
        M, K,
        x.stride(0), x.stride(1),
        BLOCK_K=BLOCK_K,
    )
    return y, inv_scale


# ---------------------------------------------------------------------------
# Weight packing/unpacking (host-side)
# ---------------------------------------------------------------------------

def pack_ternary_weights(w_int8: torch.Tensor) -> torch.Tensor:
    """Pack a `(N, K)` int8 ternary tensor (values in {-1, 0, +1}) into a
    `(N, K // 4)` uint8 tensor, 4 values per byte, low bits first.

    K must be a multiple of 4 (BitNet dimensions always are: 2560, 6912,
    128256 are all multiples of 4)."""
    assert w_int8.dtype == torch.int8
    N, K = w_int8.shape
    assert K % 4 == 0, f"K={K} must be divisible by 4"
    w_shifted = (w_int8 + 1).to(torch.uint8)     # {-1,0,1} -> {0,1,2}
    w_shifted = w_shifted.view(N, K // 4, 4)
    packed = (
        (w_shifted[..., 0])
        | (w_shifted[..., 1] << 2)
        | (w_shifted[..., 2] << 4)
        | (w_shifted[..., 3] << 6)
    )
    return packed.contiguous()


def unpack_ternary_weights(packed: torch.Tensor, K: int) -> torch.Tensor:
    """Inverse of `pack_ternary_weights` (for tests)."""
    assert packed.dtype == torch.uint8
    N, K_packed = packed.shape
    assert K_packed * 4 == K
    p = packed.to(torch.int16)
    v0 = ((p >> 0) & 0x3) - 1
    v1 = ((p >> 2) & 0x3) - 1
    v2 = ((p >> 4) & 0x3) - 1
    v3 = ((p >> 6) & 0x3) - 1
    out = torch.stack([v0, v1, v2, v3], dim=-1).reshape(N, K)
    return out.to(torch.int8)


# ---------------------------------------------------------------------------
# Tensor-core prefill kernel (M >= 16)
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        # Each mini-dot uses K = BLOCK_K // 4. Tensor cores need K >= 32 for
        # int8, so BLOCK_K must be >= 128.
        triton.Config({"BLOCK_M": 32,  "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 256, "BLOCK_K": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "BLOCK_K": 256, "GROUP_M": 8}, num_warps=4, num_stages=3),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _bit_packed_gemm_tc(
    x_ptr, wp_ptr, y_ptr,
    x_scale_ptr, w_scale_ptr,
    M, N, K,                                           # K is the UNPACKED dim
    stride_xm, stride_xk,
    stride_wn, stride_wp,                              # wp is packed, stride_wp = 1
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    tl.static_assert(BLOCK_K % 4 == 0)
    BLOCK_KP: tl.constexpr = BLOCK_K // 4

    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_kp = tl.arange(0, BLOCK_KP)

    x_row = offs_m[:, None] < M
    n_col = offs_n[None, :] < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    # 4 mini-dots per iteration: one per 2-bit slot in the packed byte.
    # Each mini-dot K = BLOCK_KP (must be >= 32 for int8 tensor cores).
    # x-tile for slot s is x[:, 4*kp + s] == x[:, slot_offset + 4*offs_kp].
    K_packed = K // 4
    for k0p in range(0, tl.cdiv(K_packed, BLOCK_KP)):
        kp_idx = k0p * BLOCK_KP + offs_kp                  # (BLOCK_KP,)
        kp_mask = kp_idx < K_packed

        w_ptrs = wp_ptr + kp_idx[:, None] * stride_wp + offs_n[None, :] * stride_wn
        wp = tl.load(w_ptrs, mask=kp_mask[:, None] & n_col, other=0)

        w0 = ((wp >> 0) & 0x3).to(tl.int8) - 1
        w1 = ((wp >> 2) & 0x3).to(tl.int8) - 1
        w2 = ((wp >> 4) & 0x3).to(tl.int8) - 1
        w3 = ((wp >> 6) & 0x3).to(tl.int8) - 1

        k_base = k0p * BLOCK_K + 4 * offs_kp               # (BLOCK_KP,)
        x_base = x_ptr + offs_m[:, None] * stride_xm
        x0 = tl.load(x_base + (k_base + 0)[None, :] * stride_xk,
                     mask=x_row & ((k_base + 0) < K)[None, :], other=0).to(tl.int8)
        x1 = tl.load(x_base + (k_base + 1)[None, :] * stride_xk,
                     mask=x_row & ((k_base + 1) < K)[None, :], other=0).to(tl.int8)
        x2 = tl.load(x_base + (k_base + 2)[None, :] * stride_xk,
                     mask=x_row & ((k_base + 2) < K)[None, :], other=0).to(tl.int8)
        x3 = tl.load(x_base + (k_base + 3)[None, :] * stride_xk,
                     mask=x_row & ((k_base + 3) < K)[None, :], other=0).to(tl.int8)

        acc = tl.dot(x0, w0, acc, out_dtype=tl.int32)
        acc = tl.dot(x1, w1, acc, out_dtype=tl.int32)
        acc = tl.dot(x2, w2, acc, out_dtype=tl.int32)
        acc = tl.dot(x3, w3, acc, out_dtype=tl.int32)

    x_scale = tl.load(x_scale_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
    w_scale = tl.load(w_scale_ptr).to(tl.float32)
    y = acc.to(tl.float32) * x_scale[:, None] * w_scale
    y = y.to(tl.bfloat16)

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, y, mask=x_row & n_col)


# ---------------------------------------------------------------------------
# Packed decode kernel (M == 1, bandwidth bound)
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 128, "BLOCK_KP": 64},  num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_KP": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 256, "BLOCK_KP": 64},  num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 256, "BLOCK_KP": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 64,  "BLOCK_KP": 128}, num_warps=4, num_stages=3),
    ],
    key=["N", "K"],
)
@triton.jit
def _bit_packed_gemv(
    x_ptr, wp_ptr, y_ptr,
    x_scale_ptr, w_scale_ptr,
    N, K,
    stride_wn, stride_wp,
    BLOCK_N: tl.constexpr, BLOCK_KP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    K_packed = K // 4
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)

    for k0p in range(0, tl.cdiv(K_packed, BLOCK_KP)):
        kp_idx = k0p * BLOCK_KP + tl.arange(0, BLOCK_KP)
        kp_mask = kp_idx < K_packed

        # Packed weight tile: (BLOCK_KP, BLOCK_N)
        wp = tl.load(
            wp_ptr + kp_idx[:, None] * stride_wp + offs_n[None, :] * stride_wn,
            mask=kp_mask[:, None] & n_mask[None, :], other=0,
        )
        w0 = ((wp >> 0) & 0x3).to(tl.int32) - 1
        w1 = ((wp >> 2) & 0x3).to(tl.int32) - 1
        w2 = ((wp >> 4) & 0x3).to(tl.int32) - 1
        w3 = ((wp >> 6) & 0x3).to(tl.int32) - 1

        k_base = k0p * BLOCK_KP * 4 + tl.arange(0, BLOCK_KP) * 4
        x0 = tl.load(x_ptr + (k_base + 0), mask=(k_base + 0) < K, other=0).to(tl.int32)
        x1 = tl.load(x_ptr + (k_base + 1), mask=(k_base + 1) < K, other=0).to(tl.int32)
        x2 = tl.load(x_ptr + (k_base + 2), mask=(k_base + 2) < K, other=0).to(tl.int32)
        x3 = tl.load(x_ptr + (k_base + 3), mask=(k_base + 3) < K, other=0).to(tl.int32)

        acc += tl.sum(x0[:, None] * w0, axis=0)
        acc += tl.sum(x1[:, None] * w1, axis=0)
        acc += tl.sum(x2[:, None] * w2, axis=0)
        acc += tl.sum(x3[:, None] * w3, axis=0)

    x_scale = tl.load(x_scale_ptr).to(tl.float32)
    w_scale = tl.load(w_scale_ptr).to(tl.float32)
    y = acc.to(tl.float32) * x_scale * w_scale
    tl.store(y_ptr + offs_n, y.to(tl.bfloat16), mask=n_mask)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def bit_linear_forward_packed(
    x: torch.Tensor,            # (..., K) bf16
    w_packed: torch.Tensor,     # (N, K//4) uint8
    K: int,                     # unpacked K
    w_scale: torch.Tensor,      # (1,) bf16 or fp32
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in replacement for AutoBitLinear.forward using 2-bit packed
    weights. `w_packed` is produced by `pack_ternary_weights`."""
    assert x.is_cuda and w_packed.is_cuda
    assert w_packed.dtype == torch.uint8
    assert w_packed.shape[1] * 4 == K
    N = w_packed.shape[0]
    orig_shape = x.shape
    assert orig_shape[-1] == K
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]

    x_q, inv_x_scale = activation_quant_int8(x2)
    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)

    if M == 1:
        grid = lambda META: (triton.cdiv(N, META["BLOCK_N"]),)
        _bit_packed_gemv[grid](
            x_q, w_packed, y,
            inv_x_scale, w_scale,
            N, K,
            w_packed.stride(0), w_packed.stride(1),
        )
    else:
        grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
        _bit_packed_gemm_tc[grid](
            x_q, w_packed, y,
            inv_x_scale, w_scale,
            M, N, K,
            x_q.stride(0), x_q.stride(1),
            w_packed.stride(0), w_packed.stride(1),
            y.stride(0), y.stride(1),
        )

    if bias is not None:
        y = y + bias.to(torch.bfloat16)
    return y.view(*orig_shape[:-1], N)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda"

    # Pack/unpack roundtrip
    w = torch.randint(-1, 2, (8, 16), device=device, dtype=torch.int8)
    wp = pack_ternary_weights(w)
    wr = unpack_ternary_weights(wp, K=16)
    assert torch.equal(w, wr), "pack/unpack roundtrip failed"
    print("pack/unpack roundtrip ok")

    for M, N, K in [(1, 2560, 2560), (32, 6912, 2560), (512, 2560, 6912), (250, 2560, 2560)]:
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
        w = torch.randint(-1, 2, (N, K), device=device, dtype=torch.int8)
        wp = pack_ternary_weights(w)
        ws = torch.tensor([0.0123], device=device, dtype=torch.bfloat16)

        # Reference matches HF AutoBitLinear math (quant+dequant, bf16 linear, * scale).
        x_q, inv_s = activation_quant_int8(x)
        x_deq = (x_q.to(torch.float32) * inv_s.unsqueeze(-1)).to(torch.bfloat16)
        y_ref = torch.nn.functional.linear(x_deq, w.to(torch.bfloat16)) * ws

        y_ours = bit_linear_forward_packed(x, wp, K, ws)

        diff = (y_ref.float() - y_ours.float()).abs()
        rel = diff.max() / y_ref.float().abs().max().clamp(min=1e-6)
        tag = "ok " if rel.item() < 1e-2 else "BAD"
        print(f"{tag} M={M:<5} N={N:<6} K={K:<6} max_abs_err={diff.max().item():.4f} "
              f"rel={rel.item():.2e} mean_abs_y={y_ref.abs().mean().item():.3f}")
