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


def centre_classes(references: torch.Tensor, max_shift: float) -> torch.Tensor:
    """Shift each reference so its centre of mass is at the box centre.

    RELION's ``--center_classes``: the centre of mass of the positive part
    of each 2D reference (this assumes the particles are white on a dark
    background) is moved to pixel ``b // 2`` by a Fourier shift, by at most
    ``max_shift`` pixels.

    Parameters
    ----------
    references : torch.Tensor
        ``(..., b, b)`` real references.
    max_shift : float
        Largest shift (pixels) applied to any reference.

    Returns
    -------
    torch.Tensor
        The centred references.
    """
    b = references.shape[-1]
    axis = torch.arange(b, dtype=references.dtype, device=references.device) - b // 2
    density = references.clamp(min=0)
    total = density.sum((-2, -1)).clamp(min=1e-30)
    com_y = (density * axis[:, None]).sum((-2, -1)) / total
    com_x = (density * axis[None, :]).sum((-2, -1)) / total
    com = torch.stack([com_x, com_y], -1)  # (..., 2) xy
    norm = com.norm(dim=-1, keepdim=True)
    com = com * (max_shift / norm.clamp(min=max_shift)).clamp(max=1.0)
    f = rfft_centered(references, 2)
    ky = torch.fft.fftfreq(b, device=references.device)[:, None]
    kx = torch.fft.rfftfreq(b, device=references.device)[None, :]
    # shift content by -com: multiply by exp(+2 pi i k . com)
    phase = 2 * torch.pi * (kx * com[..., 0, None, None] + ky * com[..., 1, None, None])
    return irfft_centered(f * torch.polar(torch.ones_like(phase), phase), (b, b))
