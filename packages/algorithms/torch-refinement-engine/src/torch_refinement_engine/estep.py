"""Expectation step: whitened batches, Gaussian scores and posteriors.

For particle ``X``, CTF ``C`` and noise power ``sigma2`` the log-likelihood
of the model slice ``P`` at shift ``s`` is (see
:mod:`torch_refinement_engine.fourier` for the conventions)::

    l = -1/2 sum_full |X - C S_s P|^2 / sigma2
      = Re <S_-s Y, P> - 1/2 <W, |P|^2> - 1/2 <|X|^2 / sigma2, 1>

with ``Y = C X / sigma2``, ``W = C^2 / sigma2`` and ``<a, b>`` the sum of
``m * conj(a) * b`` over the rfft (``m`` the Hermitian multiplicity). The
first term is a matrix multiply of (particle x shift) rows by (class x
rotation) columns, the second a matrix multiply of particle rows by the
same columns; the last does not depend on the pose.

``S_s`` multiplies by ``exp(-2 pi i k . s)``, shifting content by ``+s``, so
unshifting the data, ``S_-s Y``, is a multiplication by ``exp(+2 pi i k . s)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .fourier import (
    expand_shells,
    frequency_mask,
    rfft_centered,
    rfft_multiplicity,
    shell_index,
)

if TYPE_CHECKING:
    from .data import ParticleStack
    from .state import ParticleState


@dataclass
class Batch:
    """A batch of particles reduced to the Fourier pixels in use.

    Attributes
    ----------
    index : torch.Tensor
        ``(n,)`` indices of the particles in their stack.
    images : torch.Tensor
        ``(n, F)`` complex transforms at the kept pixels.
    ctfs : torch.Tensor
        ``(n, F)`` CTFs at the kept pixels.
    inv_noise : torch.Tensor
        ``(n, F)`` ``1 / sigma2`` at the kept pixels.
    frequencies : torch.Tensor
        ``(F, 2)`` ``xy`` frequencies of the kept pixels, cycles/pixel.
    multiplicity : torch.Tensor
        ``(F,)`` Hermitian multiplicity of the kept pixels.
    shells : torch.Tensor
        ``(F,)`` shell of the kept pixels.
    pixels : torch.Tensor
        ``(F,)`` flat indices of the kept pixels in a ``(b, b // 2 + 1)`` rfft.
    offsets : torch.Tensor
        ``(n, 2)`` current ``xy`` shifts the translational search is centred on.
    halves : torch.Tensor
        ``(n,)`` half set of each particle.
    groups : torch.Tensor
        ``(n,)`` optics group of each particle.
    box : int
        Image side.
    """

    index: torch.Tensor
    images: torch.Tensor
    ctfs: torch.Tensor
    inv_noise: torch.Tensor
    frequencies: torch.Tensor
    multiplicity: torch.Tensor
    shells: torch.Tensor
    pixels: torch.Tensor
    offsets: torch.Tensor
    halves: torch.Tensor
    groups: torch.Tensor
    box: int

    def __len__(self) -> int:
        """Number of particles."""
        return int(self.index.shape[0])

    @property
    def whitened(self) -> torch.Tensor:
        """``Y = C X / sigma2``, ``(n, F)``."""
        return self.ctfs * self.images * self.inv_noise

    @property
    def weights(self) -> torch.Tensor:
        """``W = C^2 / sigma2``, ``(n, F)``."""
        return self.ctfs**2 * self.inv_noise

    def take(self, slices: torch.Tensor) -> torch.Tensor:
        """Reduce ``(..., b, b // 2 + 1)`` slices to the kept pixels."""
        return slices.flatten(-2)[..., self.pixels]

    def unshift(self, x: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
        """``(n, F)`` to ``(n, T, F)``: undo the offset plus each of ``shifts``.

        Each particle is unshifted by its own offset plus the grid offset.
        """
        total = self.offsets[:, None, :] + shifts[None]  # (n, T, 2)
        phase = 2 * math.pi * (total @ self.frequencies.T)  # (n, T, F)
        return x[:, None, :] * torch.polar(torch.ones_like(phase), phase)


def prepare_batch(
    particles: ParticleStack,
    index: torch.Tensor,
    particle_state: ParticleState,
    noise_power: torch.Tensor,
    fftfreq_max: float,
) -> Batch:
    """Transform, mask and whiten the particles at ``index``."""
    b = particles.box
    device = particles.device
    index = index.to(device)
    keep = frequency_mask((b, b), fftfreq_max, device=device).reshape(-1)
    pixels = torch.nonzero(keep).squeeze(-1)
    shells = shell_index((b, b), device=device).reshape(-1)[pixels]
    ky = torch.fft.fftfreq(b, device=device)
    kx = torch.fft.rfftfreq(b, device=device)
    k = torch.stack(torch.meshgrid(kx, ky, indexing="xy"), dim=-1).reshape(-1, 2)
    groups = particles.optics_groups[index]
    images = rfft_centered(particles.images[index], 2).flatten(-2)[:, pixels]
    inv_noise = 1.0 / expand_shells(noise_power, shells)[groups]
    return Batch(
        index=index,
        images=images,
        ctfs=particles.ctfs[index].flatten(-2)[:, pixels],
        inv_noise=inv_noise,
        frequencies=k[pixels],
        multiplicity=rfft_multiplicity((b, b), device=device).reshape(-1)[pixels],
        shells=shells,
        pixels=pixels,
        offsets=particle_state.offsets[index],
        halves=particle_state.halves[index],
        groups=groups,
        box=b,
    )


def _real_pair(x: torch.Tensor) -> torch.Tensor:
    """Complex ``(..., F)`` to real ``(..., 2F)``: ``Re(conj(a) b)`` as a dot."""
    return torch.cat([x.real, x.imag], dim=-1)


def gaussian_score(
    batch: Batch,
    slices: torch.Tensor,
    shifts: torch.Tensor,
) -> torch.Tensor:
    """Log-likelihoods ``(n, T, K, R)``, up to a per-particle constant.

    Parameters
    ----------
    batch : Batch
        Prepared particles.
    slices : torch.Tensor
        ``(K, R, F)`` model slices at the batch's kept pixels.
    shifts : torch.Tensor
        ``(T, 2)`` ``xy`` offsets from each particle's current shift.

    Returns
    -------
    torch.Tensor
        ``Re <S_-s Y, P> - 1/2 <W, |P|^2>`` for every particle, shift, class
        and rotation.
    """
    n_classes, n_rot, _ = slices.shape
    m = batch.multiplicity
    p = slices.reshape(n_classes * n_rot, -1)
    y = batch.unshift(batch.whitened * m, shifts)  # (n, T, F)
    cross = _real_pair(y) @ _real_pair(p).T  # (n, T, K R)
    power = (batch.weights * m) @ (p.abs() ** 2).T  # (n, K R)
    ll = cross - 0.5 * power[:, None, :]
    return ll.reshape(len(batch), shifts.shape[0], n_classes, n_rot)


def data_log_likelihood_constant(batch: Batch) -> torch.Tensor:
    """``-1/2 <|X|^2 / sigma2, 1>`` per particle, the pose-free term."""
    return -0.5 * (batch.multiplicity * batch.images.abs() ** 2 * batch.inv_noise).sum(
        -1
    )


@dataclass
class Posterior:
    """Posterior over (shift, class, rotation) for a batch.

    Attributes
    ----------
    weights : torch.Tensor
        ``(n, T, K, R)`` posterior probabilities, summing to 1 per particle.
    log_evidence : torch.Tensor
        ``(n,)`` log of the normaliser (up to the pose-free constant unless
        it was passed in).
    max_posterior : torch.Tensor
        ``(n,)`` largest posterior probability.
    best : torch.Tensor
        ``(n, 3)`` ``(shift, class, rotation)`` indices of the most probable
        pose.
    n_significant : torch.Tensor
        ``(n,)`` number of poses kept (all, unless pruned).
    """

    weights: torch.Tensor
    log_evidence: torch.Tensor
    max_posterior: torch.Tensor
    best: torch.Tensor
    n_significant: torch.Tensor


def posterior(
    log_likelihood: torch.Tensor,
    batch: Batch,
    shifts: torch.Tensor,
    class_weights: torch.Tensor,
    offset_sigma: float,
    beta: float = 1.0,
    keep_mass: float | None = None,
) -> Posterior:
    """Normalise ``beta * log_likelihood + log priors`` over each particle's poses.

    Parameters
    ----------
    log_likelihood : torch.Tensor
        ``(n, T, K, R)`` from :func:`gaussian_score`.
    batch : Batch
        The batch the scores belong to (for the offsets the prior acts on).
    shifts : torch.Tensor
        ``(T, 2)`` the scored offsets from each particle's current shift.
    class_weights : torch.Tensor
        ``(K,)`` prior class probabilities.
    offset_sigma : float
        Standard deviation (pixels, per axis) of the zero-mean Gaussian prior
        on each particle's absolute shift (current offset plus grid offset).
    beta : float
        Inverse temperature: 1 is the posterior, larger values sharpen it
        towards a hard assignment, smaller ones flatten it.
    keep_mass : float | None
        If given, keep per particle only the most probable poses that hold
        this much of the posterior mass, zero the rest and renormalise.

    Returns
    -------
    Posterior
        The posterior weights and summaries.
    """
    n, n_shifts, n_classes, n_rot = log_likelihood.shape
    total = batch.offsets[:, None, :] + shifts[None]  # (n, T, 2)
    log_offset = -(total**2).sum(-1) / (2 * offset_sigma**2)
    log_class = torch.log(class_weights.clamp(min=1e-30))
    logits = (
        beta * log_likelihood
        + log_offset[:, :, None, None]
        + log_class[None, None, :, None]
    )
    flat = logits.reshape(n, -1)
    log_z = torch.logsumexp(flat, dim=-1)
    weights = torch.exp(flat - log_z[:, None])
    n_kept = torch.full((n,), flat.shape[1], device=flat.device)
    if keep_mass is not None:
        sorted_w, order = torch.sort(weights, dim=-1, descending=True)
        before = torch.cumsum(sorted_w, dim=-1) - sorted_w
        keep_sorted = before < keep_mass  # always keeps the best pose
        keep = torch.zeros_like(keep_sorted).scatter(-1, order, keep_sorted)
        weights = torch.where(keep, weights, 0)
        weights = weights / weights.sum(-1, keepdim=True)
        n_kept = keep.sum(-1)
    max_posterior, best_flat = weights.max(dim=-1)
    best = torch.stack(
        [
            best_flat // (n_classes * n_rot),
            (best_flat // n_rot) % n_classes,
            best_flat % n_rot,
        ],
        dim=-1,
    )
    return Posterior(
        weights=weights.reshape(n, n_shifts, n_classes, n_rot),
        log_evidence=log_z,
        max_posterior=max_posterior,
        best=best,
        n_significant=n_kept,
    )
