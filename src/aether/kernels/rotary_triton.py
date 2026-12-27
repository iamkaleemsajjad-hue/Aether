"""Experimental, inference-only rotary kernel for the device benchmark.

Import this module only when explicitly testing the Triton implementation.
The executor owns table construction, position selection and dynamic scaling.
"""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(
    X, Cos, Sin, Out,
    seq, xb, xt, xh, tb, tt,
    HEADS: tl.constexpr, WIDTH: tl.constexpr, ROTARY: tl.constexpr,
    INTERLEAVED: tl.constexpr, BLOCK: tl.constexpr,
):
    # One program owns a head. Packed QKV can leave gaps between tokens.
    pid = tl.program_id(0).to(tl.int64)
    row = pid // HEADS
    head = pid % HEADS
    batch = row // seq
    step = row % seq
    src = X + batch * xb + step * xt + head * xh
    dst = Out + pid * WIDTH
    table = batch * tb + step * tt
    d = tl.arange(0, BLOCK)
    active = d < ROTARY // 2
    if INTERLEAVED:
        i = d * 2
        j = i + 1
    else:
        i = d
        j = d + ROTARY // 2
    a = tl.load(src + i, active, other=0.0)
    b = tl.load(src + j, active, other=0.0)
    ci = tl.load(Cos + table + i, active, other=0.0)
    cj = tl.load(Cos + table + j, active, other=0.0)
    si = tl.load(Sin + table + i, active, other=0.0)
    sj = tl.load(Sin + table + j, active, other=0.0)
    # Preserve both eager rounding boundaries. Multiplying in float32 and
    # casting back also works for fp16 operands in Triton's CPU interpreter.
    ac = (a.to(tl.float32) * ci.to(tl.float32)).to(a.dtype)
    bs = (-b.to(tl.float32) * si.to(tl.float32)).to(a.dtype)
    bc = (b.to(tl.float32) * cj.to(tl.float32)).to(a.dtype)
    a_sin = (a.to(tl.float32) * sj.to(tl.float32)).to(a.dtype)
    tl.store(dst + i, ac + bs, active)
    tl.store(dst + j, bc + a_sin, active)
    if ROTARY < WIDTH:
        suffix = d + ROTARY
        tail = tl.load(src + suffix, suffix < WIDTH, other=0.0)
        tl.store(dst + suffix, tail, suffix < WIDTH)


def rotary(x, cos, sin, *, interleaved=False):
    """Rotate expanded factors, allowing shared positions or a table per batch."""
    if x.ndim not in (3, 4) or cos.ndim != x.ndim or cos.shape != sin.shape:
        raise ValueError("Expected [batch?, sequence, heads, width] and matching factors")
    batch = x.shape[0] if x.ndim == 4 else 1
    seq, heads, width = x.shape[-3:]
    rotated = cos.shape[-1]
    if (
        not 0 < batch * seq * heads < 2**31
        or not 0 < rotated <= width <= 1024
        or rotated % 2
        or cos.shape[-3:-1] != (seq, 1)
        or (x.ndim == 4 and cos.shape[0] not in (1, batch))
    ):
        raise ValueError("Invalid rotary width, position count or batch")
    if (
        x.dtype not in (torch.float16, torch.float32)
        or cos.stride() != sin.stride()
        or any(t.dtype != x.dtype or t.device != x.device or t.stride(-1) != 1
               or t.requires_grad or t.is_neg() for t in (x, cos, sin))
    ):
        raise ValueError("Expected matching FP16/FP32 inference layouts and unit channel stride")
    compiled = isinstance(_rotate, triton.runtime.JITFunction)
    if x.is_cuda:
        if not compiled or os.environ.get("TRITON_INTERPRET") == "1":
            raise RuntimeError("GPU timing requires compiled Triton execution")
        with torch.cuda.device(x.device):
            return _launch(x, cos, sin, batch, seq, heads, width, rotated, interleaved)
    if compiled or x.device.type != "cpu" or os.environ.get("TRITON_INTERPRET") != "1":
        raise ValueError("Rotary experiment requires CUDA or the explicit CPU interpreter")
    return _launch(x, cos, sin, batch, seq, heads, width, rotated, interleaved)


def _launch(x, cos, sin, batch, seq, heads, width, rotated, interleaved):
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    block = triton.next_power_of_2(max(rotated // 2, width - rotated))
    _rotate[(batch * seq * heads,)](
        x, cos, sin, out, seq, x.stride(0) if batch > 1 else 0,
        x.stride(-3), x.stride(-2),
        cos.stride(0) if cos.ndim == 4 and cos.size(0) > 1 else 0, cos.stride(-3),
        HEADS=heads, WIDTH=width, ROTARY=rotated, INTERLEAVED=interleaved, BLOCK=block,
        num_warps=min(4, max(1, block // 32)), enable_fp_fusion=False,
    )
    return out
