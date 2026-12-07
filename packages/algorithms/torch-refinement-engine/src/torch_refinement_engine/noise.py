"""Noise power spectra per optics group."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .fourier import n_shells, rfft_centered, rfft_multiplicity, shell_index, shell_sum

if TYPE_CHECKING:
    from .data import ParticleStack


def initial_noise_power(
    particles: ParticleStack,
    batch_size: int = 1024,
    mask: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``(G, n_shells)`` starting noise power of each optics group.

    The power spectrum of the particles minus that of their average, as
    RELION starts: particles at random poses average to a featureless blob,
    so what remains is mostly noise (plus the signal's variance, which the
    first M-step then removes). With a ``(b, b)`` particle ``mask`` the
    masked images are measured, as they are scored. Computed on ``device``
    (the stack's by default).
    """
    b = particles.box
    device = particles.device if device is None else torch.device(device)
    shells = shell_index((b, b), device=device)
    m = rfft_multiplicity((b, b), device=device)
    n_groups = particles.n_optics_groups
    power = torch.zeros(n_groups, n_shells(b), device=device)
    total = torch.zeros(n_groups, b, b // 2 + 1, dtype=torch.complex64, device=device)
    counts = torch.zeros(n_groups, device=device)
    for start in range(0, len(particles), batch_size):
        stop = min(start + batch_size, len(particles))
        images = particles.images[start:stop].to(device)
        x = rfft_centered(images if mask is None else images * mask, 2)
        groups = particles.optics_groups[start:stop].to(device)
        per_particle = shell_sum(m * x.abs() ** 2, shells, b)
        power.index_add_(0, groups, per_particle)
        total.index_add_(0, groups, x)
        counts.index_add_(0, groups, torch.ones_like(groups, dtype=torch.float32))
    counts = counts.clamp(min=1)[:, None]
    mean_power = shell_sum(m * (total / counts[..., None]).abs() ** 2, shells, b)
    pixels = shell_sum(m, shells, b)
    return (power / counts - mean_power) / pixels.clamp(min=1)
