"""Fused GroupNorm + SiLU (inference): two passes over the tensor instead of five."""
import torch

from .availability import triton_available

if triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _partial_moments_kernel(x_ptr, part_ptr, group_numel, num_chunks,
                                CHUNK: tl.constexpr, BLOCK: tl.constexpr):
        """Per-chunk ``sum(x - shift)`` and ``sum((x - shift)^2)`` of one group (shift = its first element)."""
        group = tl.program_id(0)
        chunk = tl.program_id(1)
        base = x_ptr + group.to(tl.int64) * group_numel
        shift = tl.load(base).to(tl.float32)
        s1 = tl.zeros([BLOCK], tl.float32)
        s2 = tl.zeros([BLOCK], tl.float32)
        for off in range(0, CHUNK, BLOCK):
            idx = chunk * CHUNK + off + tl.arange(0, BLOCK)
            valid = idx < group_numel
            v = tl.where(valid, tl.load(base + idx, mask=valid, other=0.0).to(tl.float32) - shift, 0.0)
            s1 += v
            s2 += v * v
        out = part_ptr + (group * num_chunks + chunk) * 2
        tl.store(out, tl.sum(s1, axis=0))
        tl.store(out + 1, tl.sum(s2, axis=0))

    @triton.jit
    def _finalize_kernel(x_ptr, part_ptr, stats_ptr, group_numel, num_chunks, eps, BLOCK: tl.constexpr):
        """Merge the chunk partials of one group, in a fixed order, into its mean and reciprocal std."""
        group = tl.program_id(0)
        shift = tl.load(x_ptr + group.to(tl.int64) * group_numel).to(tl.float32)
        s1 = tl.zeros([BLOCK], tl.float32)
        s2 = tl.zeros([BLOCK], tl.float32)
        for start in range(0, num_chunks, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            valid = idx < num_chunks
            s1 += tl.load(part_ptr + (group * num_chunks + idx) * 2, mask=valid, other=0.0)
            s2 += tl.load(part_ptr + (group * num_chunks + idx) * 2 + 1, mask=valid, other=0.0)
        n = group_numel.to(tl.float32)
        m1 = tl.sum(s1, axis=0) / n
        var = tl.maximum(tl.sum(s2, axis=0) / n - m1 * m1, 0.0)
        tl.store(stats_ptr + group * 2, shift + m1)
        tl.store(stats_ptr + group * 2 + 1, 1.0 / tl.sqrt(var + eps))

    @triton.jit
    def _apply_kernel(x_ptr, w_ptr, b_ptr, stats_ptr, y_ptr, group_numel, spatial, groups, channels_per_group,
                      SILU: tl.constexpr, BLOCK: tl.constexpr):
        group = tl.program_id(0)                       # b * groups + g
        e = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        valid = e < group_numel
        offs = group.to(tl.int64) * group_numel + e
        channel = (group % groups) * channels_per_group + e // spatial
        mean = tl.load(stats_ptr + group * 2)
        rstd = tl.load(stats_ptr + group * 2 + 1)
        x = tl.load(x_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * tl.load(w_ptr + channel, mask=valid, other=1.0).to(tl.float32) \
            + tl.load(b_ptr + channel, mask=valid, other=0.0).to(tl.float32)
        if SILU:
            y = y * tl.sigmoid(y)
        tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=valid)


def fused_group_norm_silu(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, groups: int, eps: float = 1e-5,
                          silu: bool = True) -> torch.Tensor:
    """``silu(group_norm(x))`` for ``[B, C, *spatial]``; statistics in float32, output in ``x``'s dtype. Forward only.

    A group is a contiguous block of memory, so the statistics are a plain chunked reduction (merged in a fixed order:
    the result is deterministic) and the second pass normalises, applies the affine transform and SiLU in one go.
    """
    if not triton_available():
        raise RuntimeError("the fused GroupNorm kernel needs Triton and a CUDA device")
    B, C = x.shape[:2]
    if C % groups:
        raise ValueError("channels must be divisible by groups")
    x = x.contiguous()
    spatial = x[0, 0].numel()
    group_numel = (C // groups) * spatial
    chunk, block = 8192, 1024
    num_chunks = triton.cdiv(group_numel, chunk)
    partial = torch.empty(B * groups, num_chunks, 2, device=x.device, dtype=torch.float32)
    stats = torch.empty(B * groups, 2, device=x.device, dtype=torch.float32)
    y = torch.empty_like(x)
    _partial_moments_kernel[(B * groups, num_chunks)](x, partial, group_numel, num_chunks, CHUNK=chunk, BLOCK=block)
    _finalize_kernel[(B * groups,)](x, partial, stats, group_numel, num_chunks, eps, BLOCK=128)
    _apply_kernel[(B * groups, triton.cdiv(group_numel, 4096))](
        x, weight.float().contiguous(), bias.float().contiguous(), stats, y, group_numel, spatial, groups, C // groups,
        SILU=silu, BLOCK=4096)
    return y
