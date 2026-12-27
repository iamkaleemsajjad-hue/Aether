"""Last-axis LayerNorm shared by the NumPy executors."""

from __future__ import annotations

import numpy as np


def layer_norm(
    x: np.ndarray, weight: np.ndarray, eps: float, bias: np.ndarray | None = None
) -> np.ndarray:
    """Reuse the private centered activation, preserving two-pass variance.

    The FP32 reductions follow NumPy mean's sum-then-divide order. Never
    mutate a residual, a view into a weight matrix, or recurrent state.
    Preserve NumPy's ordinary promotion and broadcasting for other inputs.
    """
    if (
        x.dtype != np.float32 or not x.ndim or not x.shape[-1]
        or weight.dtype != np.float32 or weight.shape != x.shape[-1:]
        or (bias is not None and (bias.dtype != np.float32 or bias.shape != weight.shape))
        or type(eps) not in (float, np.float32) or not 0 <= eps <= 1
    ):
        centered = x - x.mean(axis=-1, keepdims=True)
        variance = (centered ** 2).mean(axis=-1, keepdims=True)
        result = centered / np.sqrt(variance + eps) * weight
        return result if bias is None else result + bias

    width = x.shape[-1]
    mean = np.add.reduce(x, axis=-1, keepdims=True)
    mean /= width
    centered = x - mean
    variance = np.add.reduce(np.square(centered), axis=-1, keepdims=True)
    variance /= width
    variance += eps
    np.sqrt(variance, out=variance)
    centered /= variance
    centered *= weight
    if bias is not None:
        centered += bias
    return centered
