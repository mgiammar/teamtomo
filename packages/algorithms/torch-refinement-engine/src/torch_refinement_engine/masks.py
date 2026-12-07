"""Soft real-space masks for particles and references."""

from __future__ import annotations

import math

import torch


def soft_mask(
    box: int,
    ndim: int,
    radius: float,
    edge: float = 5.0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """A centred disc (2D) or ball (3D) with a raised-cosine edge outside it.

    One within ``radius`` pixels of pixel ``box // 2``, falling as a raised
    cosine to zero at ``radius + edge``: RELION's ``softMaskOutsideMap``
    (``--particle_diameter`` gives the radius, ``--maskedge`` the edge).
    """
    axis = torch.arange(box, dtype=torch.float32, device=device) - box // 2
    grids = torch.meshgrid(*([axis] * ndim), indexing="ij")
    r = torch.sqrt(sum(g**2 for g in grids))
    if edge <= 0:
        return (r <= radius).float()
    t = ((r - radius) / edge).clamp(0.0, 1.0)
    return 0.5 * (1.0 + torch.cos(math.pi * t))
