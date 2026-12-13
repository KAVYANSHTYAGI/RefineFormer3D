"""Fused window attention (inference): scores, relative bias, shift mask, softmax and the value product in one kernel."""
from typing import Optional

import torch

from .availability import triton_available

if triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _window_attention_kernel(
        qkv_ptr, bias_ptr, mask_ptr, out_ptr, scale, num_windows, N,
        C: tl.constexpr, DH: tl.constexpr, HAS_MASK: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)                                                  # window (batch * windows)
        head = tl.program_id(1)
        rows = tl.arange(0, BLOCK_N)
        cols = tl.arange(0, BLOCK_N)
        d = tl.arange(0, BLOCK_D)
        row_ok, col_ok, d_ok = rows < N, cols < N, d < DH

        # qkv is [B_, N, 3, heads, DH] contiguous: q at +0, k at +C, v at +2C inside a token's 3C features
        base = qkv_ptr + b * N * 3 * C + head * DH
        q = tl.load(base + rows[:, None] * 3 * C + d[None, :], mask=row_ok[:, None] & d_ok[None, :], other=0.0)
        k = tl.load(base + C + rows[:, None] * 3 * C + d[None, :], mask=row_ok[:, None] & d_ok[None, :], other=0.0)
        v = tl.load(base + 2 * C + rows[:, None] * 3 * C + d[None, :], mask=row_ok[:, None] & d_ok[None, :], other=0.0)

        q = (q.to(tl.float32) * scale).to(k.dtype)
        s = tl.dot(q, tl.trans(k), input_precision="ieee")                    # [BLOCK_N, BLOCK_N] in float32
        pair = rows[:, None] * N + cols[None, :]
        pair_ok = row_ok[:, None] & col_ok[None, :]
        s += tl.load(bias_ptr + head * N * N + pair, mask=pair_ok, other=0.0).to(tl.float32)
        if HAS_MASK:
            w = b % num_windows
            s += tl.load(mask_ptr + w * N * N + pair, mask=pair_ok, other=0.0).to(tl.float32)
        s = tl.where(col_ok[None, :], s, float("-inf"))

        p = tl.exp(s - tl.max(s, axis=1)[:, None])
        p = p / tl.sum(p, axis=1)[:, None]
        o = tl.dot(p.to(v.dtype), v, input_precision="ieee")                   # [BLOCK_N, BLOCK_D]
        tl.store(out_ptr + b * N * C + rows[:, None] * C + head * DH + d[None, :], o.to(out_ptr.dtype.element_ty),
                 mask=row_ok[:, None] & d_ok[None, :])


def _pow2(n: int, minimum: int = 16) -> int:
    return max(minimum, 1 << (n - 1).bit_length())


def fused_window_attention(qkv: torch.Tensor, bias: torch.Tensor, mask: Optional[torch.Tensor], num_heads: int,
                           scale: float) -> torch.Tensor:
    """``softmax(scale * q k^T + bias + mask) v`` for every (window, head).

    Args:
        qkv: ``[B_, N, 3 * C]`` output of the qkv projection (``B_`` = batch x windows, ``N`` tokens per window).
        bias: ``[heads, N, N]`` relative position bias.
        mask: ``[nW, N, N]`` additive shift mask (window ``b`` uses ``mask[b % nW]``) or ``None``.
    Returns ``[B_, N, C]`` (heads already merged), ready for the output projection. Forward only.
    """
    if not triton_available():
        raise RuntimeError("the fused window-attention kernel needs Triton and a CUDA device")
    B_, N, C3 = qkv.shape
    C = C3 // 3
    dh = C // num_heads
    qkv = qkv.contiguous()
    bias = bias.contiguous().to(torch.float32)
    has_mask = mask is not None
    mask = mask.contiguous().to(torch.float32) if has_mask else bias
    out = torch.empty(B_, N, C, device=qkv.device, dtype=qkv.dtype)
    _window_attention_kernel[(B_, num_heads)](
        qkv, bias, mask, out, scale, mask.shape[0] if has_mask else 1, N,
        C=C, DH=dh, HAS_MASK=has_mask, BLOCK_N=_pow2(N), BLOCK_D=_pow2(dh), num_warps=4)
    return out
