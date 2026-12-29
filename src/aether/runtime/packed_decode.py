"""Lossless storage for single-row CPU projections, explicitly opted in at load.

The execution dtype stays FP32. A matrix is eligible only if widening the
stored upper words or binary16 values restores every original FP32 bit and its native dot product
matches the installed linear operator on signed probes. No weight rounding,
new artifact format, or global thread settings are required.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aether.utils.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

logger = get_logger(__name__)


def _supported(torch: Any) -> bool:
    # Other BLAS implementations and even other MKL instruction sets can
    # have a different reduction tree. Probe the process ISA separately in
    # the native provider before attempting to load or call the symbol.
    return (
        torch.backends.mkl.is_available()
        and getattr(torch.backends.cpu, "get_cpu_capability", lambda: "")() == "AVX2"
        and torch.get_num_threads() <= 2
        and not torch.are_deterministic_algorithms_enabled()
    )


def _eligible(w: Any, torch: Any) -> bool:
    if (
        w.ndim != 2
        or w.dtype != torch.float32
        or w.device.type != "cpu"
        or w.layout != torch.strided
        or not w.is_contiguous()
        or w.requires_grad
        or w.is_neg()
    ):
        return False
    rows, cols = w.shape
    # Keep tails and small, cache-resident projections on the reference
    # path. The native ABI uses signed 32-bit dimensions and size_t offsets.
    return (
        0 < rows < 2**31
        and 0 < cols < 2**31
        and rows % 64 == cols % 64 == 0
        and rows * cols >= 256 * 1024
    )


def _pack_exact(w: Any, torch: Any, pack: Any = None, *, half: bool = False) -> Any | None:
    """No tolerance. Also check the sign of zero and reject nonfinite weights."""
    if not _eligible(w, torch):
        return None
    if pack is not None:
        # Reject ordinary full-precision checkpoints before reserving a
        # vocabulary-sized destination. The full scan still checks every
        # bit, even for a matrix with an all-zero prefix.
        storage = torch.float16 if half else torch.bfloat16
        prefix = torch.empty(1024, dtype=storage, device="cpu")
        if pack(w.data_ptr(), prefix.data_ptr(), prefix.numel()) != 1:
            return None
        encoded = torch.empty_like(w, dtype=storage)
        if pack(w.data_ptr(), encoded.data_ptr(), w.numel()) != 1:
            return None
        return encoded
    # Bound FP32 round-trip scratch space, including for a large tied head.
    flat = w.view(-1)
    packed = None
    block = 256 * 1024
    for start in range(0, flat.numel(), block):
        slab = flat[start : start + block]
        encoded = slab.half() if half else slab.bfloat16()
        if not torch.equal(encoded.float().view(torch.int32), slab.view(torch.int32)):
            return None
        if not torch.isfinite(slab).all().item():
            return None
        if packed is None:
            packed = torch.empty_like(flat, dtype=encoded.dtype)
        packed[start : start + block].copy_(encoded)
    return packed.view(w.shape)


class PackedDecode:
    """One FP32 executor's optional, CPU-only matrix-vector plan."""

    def __init__(
        self,
        torch: Any,
        kernel: Any,
        pack: Any = None,
        *,
        half_kernel: Any = None,
        half_pack: Any = None,
    ) -> None:
        self.torch = torch
        self.kernel = kernel
        self.pack = pack
        self.half_kernel = half_kernel
        self.half_pack = half_pack
        # Only a specific, admitted weight/bias pair may use the extra add.
        # Holding the pair also prevents Python object ID reuse.
        self._biased: dict[int, tuple[Any, Any]] = {}
        self.half_matrices = 0
        self.embedding_bytes_saved = 0
        self.threads = torch.get_num_threads()
        self.packed = 0
        self.saved_bytes = 0
        self.workspace_elements = 0
        self.mismatches = 0
        self.calls = 0
        self.expansions = 0

    def _gemv(self, x: Any, weight: Any) -> Any:
        rows, cols = weight.shape
        out = x.new_empty((*x.shape[:-1], rows))
        # Keep all three owning tensors alive across the native call. No
        # raw address is retained, including on a cache or process handoff.
        kernel = self.half_kernel if weight.dtype == self.torch.float16 else self.kernel
        if (
            kernel is None
            or kernel(weight.data_ptr(), x.data_ptr(), out.data_ptr(), rows, cols) != 1
        ):
            raise RuntimeError("packed FP32 GEMV refused a qualified matrix")
        return out

    def qualify(self, weight: Any, generator: Any, bias: Any = None) -> Any:
        """Keep the unmodified source whenever the storage or compute test fails."""
        torch = self.torch
        if bias is not None and (
            weight.ndim != 2
            or bias.shape != (weight.shape[0],)
            or bias.dtype != torch.float32
            or bias.device.type != "cpu"
            or not bias.is_contiguous()
            or bias.requires_grad
        ):
            return weight
        packed = _pack_exact(weight, torch, self.pack)
        if packed is None and self.half_kernel is not None:
            packed = _pack_exact(weight, torch, self.half_pack, half=True)
        if packed is None:
            return weight
        # Unlike a constant vector, full-precision inputs exercise the FMA
        # rounding order. A private generator preserves the caller's RNG.
        for _ in range(2):
            x = torch.randn(
                (1, weight.shape[1]), generator=generator, device="cpu", dtype=torch.float32
            )
            oracle = torch.nn.functional.linear(x, weight)
            result = self._gemv(x, packed)
            if not torch.isfinite(oracle).all().item() or not torch.equal(
                oracle.view(torch.int32), result.view(torch.int32)
            ):
                self.mismatches += 1
                return weight
            if bias is not None:
                # An addmm implementation may accumulate the bias *inside*
                # the dot. Prove both shapes independently with this bias.
                result.add_(bias)
                for value in (x, x.unsqueeze(0)):
                    expected = torch.nn.functional.linear(value, weight, bias).view_as(result)
                    if not torch.isfinite(expected).all().item() or not torch.equal(
                        expected.view(torch.int32), result.view(torch.int32)
                    ):
                        self.mismatches += 1
                        return weight
        if bias is not None:
            self._biased[id(packed)] = (packed, bias)
        self.packed += 1
        self.half_matrices += int(packed.dtype == torch.float16)
        self.saved_bytes += weight.numel() * 2
        return packed

    def for_rows(self, rows: int) -> Any:
        """Bind a request-local expansion buffer for multi-row dense GEMMs."""
        if rows == 1:
            return self.project
        torch = self.torch
        scratch = None

        def expand(x: Any, weight: Any, bias: Any | None = None) -> Any:
            nonlocal scratch
            if weight.dtype not in (torch.bfloat16, torch.float16):
                return torch.nn.functional.linear(x, weight, bias)
            if not torch.is_inference_mode_enabled() or weight.numel() > self.workspace_elements:
                return self.project(x, weight, bias)
            if scratch is None:
                scratch = torch.empty(self.workspace_elements, dtype=torch.float32, device="cpu")
            matrix = scratch[: weight.numel()].view_as(weight)
            matrix.copy_(weight)
            self.expansions += 1
            return torch.nn.functional.linear(x, matrix, bias)

        return expand

    def project(self, x: Any, weight: Any, bias: Any | None = None) -> Any:
        """Run an admitted projection, preserving full-matrix semantics on fallback."""
        torch = self.torch
        if weight.dtype not in (torch.bfloat16, torch.float16):
            return torch.nn.functional.linear(x, weight, bias)
        # Revalidate tensor layout before crossing the raw-pointer boundary.
        # In particular, a sliced view may have a nontrivial leading stride.
        if (
            (bias is None or (
                x.ndim in (2, 3)
                and id(weight) in self._biased
                and self._biased[id(weight)][1] is bias
            ))
            and x.ndim >= 1
            and weight.ndim == 2
            and x.numel() == x.shape[-1] == weight.shape[1]
            and x.dtype == torch.float32
            and x.device.type == weight.device.type == "cpu"
            and x.layout == weight.layout == torch.strided
            and x.is_contiguous()
            and weight.is_contiguous()
            and not x.is_neg()
            and not weight.is_neg()
            and 0 < weight.shape[0] < 2**31
            and 0 < weight.shape[1] < 2**31
            and weight.shape[0] % 64 == weight.shape[1] % 64 == 0
            and torch.is_inference_mode_enabled()
            and not torch.are_deterministic_algorithms_enabled()
            and torch.get_num_threads() == self.threads
            and not torch.is_autocast_enabled("cpu")
        ):
            result = self._gemv(x, weight)
            self.calls += 1
            return result if bias is None else result.add_(bias)
        # Preserve the original GEMM shape, bias handling and reduction
        # order for prefill and batched rows. Expand one matrix at a time.
        self.expansions += 1
        return torch.nn.functional.linear(x, weight.float(), bias)

    def report(self) -> dict[str, Any]:
        """Separate calls to the native kernel from FP32 expansions."""
        return {
            "kernel": "aether_packed_gemv_f32"
            if not self.half_matrices
            else ("aether_packed_half_gemv_f32" if self.half_matrices == self.packed else "mixed"),
            "packer": (
                "aether_pack_exact_half_f32" if self.half_pack is not None
                and self.half_matrices == self.packed and self.packed
                else "aether_pack_exact_f32" if self.pack is not None and not self.half_matrices
                else "mixed" if self.half_matrices and self.half_matrices < self.packed
                else "torch"
            ),
            "biased_matrices": len(self._biased),
            "storage": "lossless_bfloat16"
            if not self.half_matrices
            else ("lossless_float16" if self.half_matrices == self.packed else "lossless_mixed"),
            "binary16_matrices": self.half_matrices,
            "compute": "float32",
            "threads": self.threads,
            "packed_matrices": self.packed,
            "weight_bytes_saved": self.saved_bytes,
            "embedding_bytes_saved": self.embedding_bytes_saved,
            "prefill_workspace_bytes": 4 * self.workspace_elements,
            "probe_mismatches": self.mismatches,
            "gemv_calls": self.calls,
            "expanded_calls": self.expansions,
        }


def prepare_owned_cpu_decoder(engine: Any) -> str | None:
    """Consume a private Torch CPU loader's host matrices. Return a refusal reason.

    Only for a newly built executor with sole ownership of the source. Never
    run on an already-serving engine, on a caller's CPU model, or during
    batched promotion. All work here precedes the first inference request.
    """
    from aether.kernels.native_cpu import get_native_kernels
    from aether.runtime.torch_engine import TorchAEGEngine, host_weights_reclaimable

    if type(engine) is not TorchAEGEngine or engine.device.type != "cpu":
        return "requires an unsharded Torch CPU decoder"
    if engine.retain_host_weights or not host_weights_reclaimable():
        return "host weights must be retained"
    if engine.host_weights_released or engine._projection_rows is not None or engine._packed_decode:
        return "requires a fresh privately owned decoder"
    torch = engine.torch
    if engine.compute_dtype != torch.float32 or not _supported(torch):
        return "requires FP32, AVX2 MKL, one or two Torch threads and ordinary execution"
    if torch.is_autocast_enabled("cpu"):
        return "CPU autocast is active"
    provider = get_native_kernels()
    native = provider._packed_decode_f32()
    if native is None:
        return "native AVX2/FMA kernel unavailable"
    plan = PackedDecode(
        torch, *native, half_kernel=provider._packed_half_gemv(),
        half_pack=provider._exact_half_packer(),
    )
    generator = torch.Generator(device="cpu").manual_seed(5127)
    with torch.no_grad():
        for layer, source in zip(engine.layers, engine.weights.layers, strict=True):
            for name in engine._PROBE_NAMES:
                w = layer.get(name)
                if w is not None:
                    bias = layer.get(name.removesuffix("_weight") + "_bias")
                    layer[name] = plan.qualify(w, generator, bias)
                    if layer[name] is not w:
                        plan.workspace_elements = max(plan.workspace_elements, w.numel())
                    del w
            if plan.packed:
                # Tensors left in FP32 already have an owning Torch reference.
                # Reclaim each converted layer before packing the next one.
                engine.host_bytes_streamed += engine._drop_host_layer(source)
        if engine.lm_head.shape[1] == engine.embedding.shape[1]:
            tied = engine.lm_head is engine.embedding
            engine.lm_head = plan.qualify(engine.lm_head, generator)
            if tied:
                engine.embedding = engine.lm_head
            elif plan.packed:
                # This private loader has already qualified and replaced the
                # output tensor. Free its untied host owner before allocating
                # the input table, counting it exactly once during release.
                if engine.lm_head.dtype != torch.float32:
                    source_head = engine.weights.lm_head
                    if source_head is not None and source_head is not engine.weights.embedding:
                        engine.host_bytes_streamed += source_head.nbytes
                        engine.weights.lm_head = None
                        del source_head
                # Only looked-up rows are widened. An untied input table is
                # never used as a GEMM operand and needs no new math kernel.
                table = _pack_exact(engine.embedding, torch, plan.pack)
                if table is None and plan.half_kernel is not None:
                    table = _pack_exact(engine.embedding, torch, plan.half_pack, half=True)
                if table is not None:
                    engine.embedding = table
                    plan.embedding_bytes_saved = table.numel() * 2
                    plan.saved_bytes += plan.embedding_bytes_saved
    if not plan.packed:
        return f"no eligible exact projections ({plan.mismatches} failed kernel probes)"
    engine._packed_decode = plan
    engine._strategies = None
    engine.release_host_weights()
    return None


def load_packed_decoder(root: Path, *, allow_uncertified: bool = False) -> Any | None:
    """Return a private packed executor or let the backend load its normal CPU engine."""
    import torch

    from aether.runtime.aeg_loader import load_engine_from_path
    from aether.runtime.cpu_engine import CPUExecutionEngine
    from aether.runtime.torch_engine import TorchAEGEngine

    if not _supported(torch):
        logger.warning("Packed CPU decode unavailable for this CPU, thread count or mode")
        return None
    host = load_engine_from_path(
        root, prepare_native_kernels=False, allow_uncertified=allow_uncertified
    )
    if type(host) is not CPUExecutionEngine:
        logger.warning("Packed CPU decode unavailable for %s", type(host).__name__)
        return None
    engine = TorchAEGEngine(host, "cpu")
    reason = prepare_owned_cpu_decoder(engine)
    if reason:
        logger.warning("Packed CPU decode declined: %s", reason)
        return None
    logger.info("Selected packed CPU decode: %s", engine.projection_report())
    return engine
