"""Maximisation step: regularised reconstruction and parameter updates.

With posterior weights fixed, the MAP reference at each Fourier pixel is::

    V = sum Gamma A^T (S_-s C X / sigma2) / (sum Gamma A^T (C^2 / sigma2) + 1 / tau^2)

-- :func:`reconstruct` divides the accumulated data by the accumulated weight
plus the prior term, where ``tau^2`` (the prior power ``E|V(k)|^2``) is
spread over the accumulator grid by shell and multiplied by the grid's
oversampling, which dilutes the accumulated weight per pixel.

The prior power comes either from the references themselves (classification,
:func:`prior_power_from_references`) or from the agreement of two
independently refined half sets (gold-standard refinement,
:func:`prior_power_from_fsc`). The noise power, class weights and offset
prior are the posterior-weighted averages the statistics hold.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .fourier import (
    expand_shells,
    rfft_centered,
    rfft_multiplicity,
    shell_index,
    shell_mean,
    shell_sum,
)

if TYPE_CHECKING:
    from .accumulate import SufficientStats
    from .projectors import Projector


def reconstruct(
    stats: SufficientStats,
    projector: Projector,
    prior_power: torch.Tensor | None,
    min_shell: int = 0,
) -> torch.Tensor:
    """``(H, K, *(b,) * ndim)`` real references from the statistics.

    Parameters
    ----------
    stats : SufficientStats
        Accumulated data and weights, ``(H, K, *grid)``.
    projector : Projector
        The projector the statistics were accumulated with.
    prior_power : torch.Tensor | None
        ``(H, K, n_shells)`` prior power ``tau^2``. ``None`` reconstructs
        without a prior (``data / weight`` where the weight is non-zero).
    min_shell : int
        Shells below this get no prior term (RELION's ``minres_map``, 5):
        the lowest frequencies are well measured and their power is
        dominated by the solvent mask.

    Returns
    -------
    torch.Tensor
        The references in real space.
    """
    data, weight = stats.data, stats.weight
    floor = 1e-6 * weight.flatten(2).amax(-1).clamp(min=1e-30)
    floor = floor.reshape(*floor.shape, *([1] * (weight.ndim - 2)))
    plain = torch.where(weight > floor, data / weight.clamp(min=1e-30), 0)
    if prior_power is None:
        ratio = plain
    else:
        shells = projector.grid_shells(device=weight.device)
        tau2 = expand_shells(prior_power.to(weight.dtype), shells)
        inv = 1.0 / (projector.oversampling * tau2.clamp(min=1e-30))
        ratio = data / (weight + inv)
        if min_shell > 0:
            ratio = torch.where(shells < min_shell, plain, ratio)
    h, k = data.shape[:2]
    real = projector.to_real(ratio.reshape(h * k, *projector.grid_shape))
    return real.reshape(h, k, *real.shape[1:])


def _power_spectrum(references: torch.Tensor, ndim: int) -> torch.Tensor:
    """``(..., n_shells)`` shell mean of ``|F(v)|^2`` over the full transform."""
    b = references.shape[-1]
    shape = (b,) * ndim
    f = rfft_centered(references, ndim)
    shells = shell_index(shape, device=references.device)
    m = rfft_multiplicity(shape, device=references.device)
    return shell_mean(f.abs() ** 2, shells, b, weights=m)


def prior_power_from_references(
    references: torch.Tensor, ndim: int, fudge: float = 1.0
) -> torch.Tensor:
    """``(..., n_shells)`` prior power ``fudge * <|V(k)|^2>`` per shell.

    The empirical-Bayes estimate classification uses: the power of the
    current references, times RELION's regularisation parameter ``T``
    (``fudge``; larger trusts the data more).
    """
    return fudge * _power_spectrum(references, ndim)


def fourier_shell_correlation(
    a: torch.Tensor, b: torch.Tensor, ndim: int
) -> torch.Tensor:
    """``(..., n_shells)`` FSC (or FRC) between real arrays, engine shells."""
    side = a.shape[-1]
    shape = (side,) * ndim
    fa, fb = rfft_centered(a, ndim), rfft_centered(b, ndim)
    shells = shell_index(shape, device=a.device)
    m = rfft_multiplicity(shape, device=a.device)
    num = shell_sum(m * (fa * fb.conj()).real, shells, side)
    den = shell_sum(m * fa.abs() ** 2, shells, side) * shell_sum(
        m * fb.abs() ** 2, shells, side
    )
    return num / den.clamp(min=1e-30).sqrt()


def mean_weight(stats: SufficientStats, projector: Projector) -> torch.Tensor:
    """``(H, K, n_shells)`` shell mean of the accumulated weight, unpadded.

    The weight per pixel an unpadded grid would hold: the padded grid's
    shell mean times its oversampling.
    """
    shells = projector.grid_shells(device=stats.weight.device)
    return projector.oversampling * shell_mean(stats.weight, shells, projector.box)


def prior_power_from_fsc(
    fsc: torch.Tensor,
    mean_weight: torch.Tensor,
    fudge: float = 1.0,
    fsc_floor: float = 1e-3,
) -> torch.Tensor:
    """Prior power from the half-set FSC: ``fudge * SNR / mean weight``.

    Each half set's reconstruction has spectral SNR ``FSC / (1 - FSC)``,
    and a Wiener filter with that SNR has ``tau^2 = SNR / W``, ``W`` the
    accumulated weight (``sum C^2 / sigma2``) per pixel.

    Parameters
    ----------
    fsc : torch.Tensor
        ``(..., n_shells)`` FSC between the two half sets.
    mean_weight : torch.Tensor
        ``(..., n_shells)`` unpadded accumulated weight, :func:`mean_weight`.
    fudge : float
        RELION's regularisation parameter ``T``.
    fsc_floor : float
        FSC values are clamped to ``[fsc_floor, 0.999]``.
    """
    fsc = fsc.clamp(min=fsc_floor, max=0.999)
    return fudge * (fsc / (1 - fsc)) / mean_weight.clamp(min=1e-30)


def update_noise_power(old: torch.Tensor, stats: SufficientStats) -> torch.Tensor:
    """``(G, n_shells)`` noise power from the residuals, old values elsewhere."""
    measured = stats.residual_pixels > 0
    new = stats.residual_power / stats.residual_pixels.clamp(min=1)
    return torch.where(measured, new.to(old.dtype), old)


def update_class_weights(stats: SufficientStats) -> torch.Tensor:
    """``(K,)`` posterior mass fraction of each class."""
    mass = stats.class_mass.float()
    return mass / mass.sum().clamp(min=1e-30)


def update_offset_sigma(stats: SufficientStats, minimum: float = 0.5) -> float:
    """Per-axis standard deviation of the absolute shifts."""
    n = float(stats.n_particles.item())
    if n == 0:
        return minimum
    return max(minimum, math.sqrt(float(stats.offset_sq.item()) / (2 * n)))


def resolution_shell(score: torch.Tensor, threshold: float) -> int:
    """Last shell of the leading run where ``score >= threshold``.

    ``score`` is ``(n_shells,)``, e.g. an FSC (threshold 0.143) or a
    spectral SNR (threshold 1); shell 0 always counts.
    """
    below = torch.nonzero(score[1:] < threshold).squeeze(-1)
    if below.numel() == 0:
        return int(score.shape[-1]) - 1
    return int(below[0].item())
