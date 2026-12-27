"""Physical encoder parameter ownership, shared by ingestion and execution."""

from __future__ import annotations


def encoder_layer_sources(
    depth: int, groups: int | None, inner: int = 1
) -> range | tuple[int, ...]:
    """Map executed blocks to their first occurrence in the artifact.

    An ALBERT outer step executes each inner block of one group. Keep the
    logical graph intact but serialize each distinct block only once.
    """
    if groups is None:
        if inner != 1:
            raise ValueError("inner blocks require encoder groups")
        return range(depth)
    if inner < 1 or depth % inner or not 1 <= groups <= depth // inner:
        raise ValueError("invalid ALBERT encoder group layout")
    outer = depth // inner
    return tuple(
        encoder_group_start(step * groups // outer, outer, groups) * inner + block
        for step in range(outer)
        for block in range(inner)
    )


def encoder_group_start(group: int, outer: int, groups: int) -> int:
    """First step whose floor(step * groups / outer) selects this group."""
    return (group * outer + groups - 1) // groups
