"""Isolated single-kernel experiment for the Torch AEG prefill and decode paths."""


class RotaryExperiment:
    """Check the first invocation of each layout before accepting warm timings."""

    def __init__(self, *args, **kwargs):
        from aether.kernels.rotary_triton import rotary

        super().__init__(*args, **kwargs)
        self._kernel = rotary
        self.rotary_calls = 0
        self.rotary_layouts = set()

    def _rope(self, x, cos, sin):
        if cos.size(-1) != self.rotary_dim:
            raise ValueError("Mismatched AEG rotary dimension")
        result = self._kernel(x, cos, sin, interleaved=self.rope_interleaved)
        shape = (x.shape, x.stride(), cos.shape, cos.stride(), x.dtype, x.device)
        if shape not in self.rotary_layouts:
            expected = super()._rope(x, cos, sin)
            bits = self.torch.int16 if x.dtype == self.torch.float16 else self.torch.int32
            if not self.torch.equal(result.view(bits), expected.view(bits)):
                raise ArithmeticError(f"Rotary bitwise check failed for {shape}")
            self.rotary_layouts.add(shape)
        self.rotary_calls += 1
        return result
