"""Soft real-space masks for references."""

from __future__ import annotations

import torch
from torch_grid_utils import circle, sphere


def soft_mask(
    box: int,
    ndim: int,
    radius: float,
    edge: float = 3.0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """A centred disc (2D) or ball (3D) of ``radius`` pixels with a soft edge.

    A raised-cosine edge about ``edge`` pixels wide, centred on ``radius``,
    on a ``(box,) * ndim`` grid centred on pixel ``box // 2``
    (:func:`torch_grid_utils.circle` / :func:`torch_grid_utils.sphere`).
    """
    shape_fn = circle if ndim == 2 else sphere
    return shape_fn(
        radius=radius,
        image_shape=(box,) * ndim,  # type: ignore[arg-type]
        smoothing_radius=edge,
        device=torch.device(device) if device is not None else None,
    ).clamp(min=0.0)
