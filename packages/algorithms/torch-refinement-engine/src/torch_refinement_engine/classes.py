"""Class housekeeping: reseeding classes that have emptied.

EM on a mixture has local optima in which two true classes share one
reference and another reference, fitting nothing, loses all its particles;
nothing then draws it back. :func:`reseed_small_classes` splits the most
populated class into two perturbed copies, one in place of each emptied
class (in the spirit of split-and-merge EM, Ueda et al. 2000): if that
class holds two kinds of particle, the perturbation lets them separate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .fourier import irfft_centered, rfft_centered

if TYPE_CHECKING:
    from .state import ModelState


def reseed_small_classes(
    model: ModelState,
    min_weight: float,
    perturbation: float = 0.3,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Replace classes lighter than ``min_weight`` by splits of the heaviest.

    For each class whose weight is below ``min_weight`` (lightest first) the
    currently heaviest class ``j`` is split: with ``d`` random-phase noise
    whose amplitude at each Fourier pixel is ``perturbation`` times that of
    reference ``j``, the light class becomes ``V_j - d`` and class ``j``
    becomes ``V_j + d``; both take half of ``j``'s weight and its prior
    power. Updates ``model`` in place.

    Parameters
    ----------
    model : ModelState
        The model; references, prior power and class weights change.
    min_weight : float
        Classes with a smaller prior probability are reseeded.
    perturbation : float
        Relative amplitude of the perturbation.
    generator : torch.Generator | None
        Random generator on the references' device.

    Returns
    -------
    list[int]
        The reseeded classes.
    """
    ndim = model.references.ndim - 2
    weights = model.class_weights.clone()
    references = model.references.clone()
    prior = model.prior_power.clone()
    reseeded: list[int] = []
    for k in torch.argsort(weights).tolist():
        if weights[k] >= min_weight:
            break
        j = int(torch.argmax(weights))
        if j == k:
            break
        shape = references.shape[-ndim:]
        f = rfft_centered(references[:, j], ndim)
        noise = torch.randn(
            f.shape, dtype=f.dtype, device=f.device, generator=generator
        )
        d = irfft_centered(perturbation * f.abs() * noise, shape)
        source = references[:, j].clone()
        references[:, j] = source + d
        references[:, k] = source - d
        prior[:, k] = prior[:, j]
        weights[j] = weights[k] = 0.5 * weights[j]
        reseeded.append(k)
    model.references = references
    model.prior_power = prior
    model.class_weights = weights / weights.sum()
    return reseeded
