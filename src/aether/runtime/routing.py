"""Dispatch metadata for token-wise routed expert blocks."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, TypeVar

_Expert = TypeVar("_Expert")


def routed_inputs(
    experts: list[_Expert], selected: Any, routing: Any, hidden: Any, *, torch: Any = None,
) -> Iterator[tuple[_Expert, Any, Any, Any]]:
    """Yield expert, source, probability column and destination in bank order.

    Each expert in one top-k row has exactly one source and one destination.
    Fetch those k indices once. Keep probabilities on the execution device.
    Reordering contributions by probability could change floating-point sums.
    Multiple tokens retain their usual row gathering and scatter reductions.
    """
    if hidden.shape[0] == 1:
        for index, slot in sorted((e, i) for i, e in enumerate(selected[0].tolist())):
            yield experts[index], hidden, routing[:, slot:slot + 1], None
        return

    if torch is None:
        import numpy as np

        for index, expert in enumerate(experts):
            rows, slots = np.where(selected == index)
            if rows.size:
                yield expert, hidden[rows], routing[rows, slots, None], rows
    else:
        # In small CPU batches, even distinct assignments can only touch
        # a fraction of a large bank. Skip empty experts when this will
        # eliminate at least half the scans. Bound metadata by the number
        # of assignments and visit experts in the original reduction order.
        # Never introduce a device-to-host transfer for this shortcut.
        indices: Iterable[int] = range(len(experts))
        if selected.device.type == "cpu" and 2 * selected.numel() <= len(experts):
            indices = sorted(set(selected.reshape(-1).tolist()))
        for index in indices:
            rows, slots = torch.where(selected == index)
            if rows.numel():
                yield experts[index], hidden.index_select(0, rows), routing[rows, slots].unsqueeze(-1), rows
