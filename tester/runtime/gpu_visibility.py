"""Resolve GPU IDs against CUDA_VISIBLE_DEVICES.

aq assigns GPUs by setting CUDA_VISIBLE_DEVICES before starting the command.
Inside that process the assigned cards are logical 0..N-1; physical indices
outside the assignment must never be used.  These helpers are the single
translation point between logical CLI IDs and physical NVML IDs.
"""

from __future__ import annotations

import os

_INT_ENV = "CUDA_VISIBLE_DEVICES"


def visible_physical_gpu_ids() -> tuple[int, ...] | None:
    """Return physical GPU indices from CUDA_VISIBLE_DEVICES.

    None means the variable is unset (no external restriction, use NVML order).
    An empty tuple means the variable is set to an empty/hidden list.
    Only integer indices are supported; aq uses integer indices.
    """
    raw = os.environ.get(_INT_ENV)
    if raw is None:
        return None
    ids: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part or part == "-1":
            continue
        if not part.isdigit():
            raise ValueError(
                "CUDA_VISIBLE_DEVICES must contain non-negative integer GPU "
                f"indices, got {part!r}; GPU UUIDs are not supported"
            )
        ids.append(int(part))
    return tuple(ids)


def visible_gpu_count(physical_count: int) -> int:
    """Number of GPUs visible to this process."""
    visible = visible_physical_gpu_ids()
    if visible is None:
        return int(physical_count)
    return len(visible)


def logical_to_physical(gpu_ids) -> tuple[int, ...]:
    """Map logical CLI ids (0..visible-1) to physical NVML indices."""
    visible = visible_physical_gpu_ids()
    ids = tuple(int(gpu_id) for gpu_id in gpu_ids)
    if visible is None:
        return ids
    mapped: list[int] = []
    for gpu_id in ids:
        if gpu_id < 0 or gpu_id >= len(visible):
            raise ValueError(
                f"invalid logical GPU id {gpu_id}: CUDA_VISIBLE_DEVICES exposes "
                f"{len(visible)} GPU(s), so valid ids are [0, {len(visible)})"
            )
        mapped.append(visible[gpu_id])
    return tuple(mapped)
