"""Sufficient statistics of an expectation step, and their accumulation.

Everything the M-step needs is a sum over particles, so the statistics of
two batches (or two GPUs) add. Within a batch the posterior-weighted data
are first summed in slice space -- ``D = Gamma^T (S_-s Y)`` and
``W = (sum_s Gamma)^T W`` are matrix multiplies -- and each pose with any
posterior mass is then backprojected once, rather than once per particle.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from .fourier import n_shells, shell_sum

if TYPE_CHECKING:
    from .estep import Batch, Posterior
    from .projectors import Projector


@dataclass
class SufficientStats:
    """Additive statistics of an expectation step.

    Attributes
    ----------
    data : torch.Tensor
        ``(H, K, *grid)`` backprojected ``sum Gamma S_-s C X / sigma2``.
    weight : torch.Tensor
        ``(H, K, *grid)`` backprojected ``sum Gamma C^2 / sigma2``.
    class_mass : torch.Tensor
        ``(K,)`` posterior mass of each class.
    residual_power : torch.Tensor
        ``(G, n_shells)`` posterior-weighted ``sum m |X - C S P|^2`` per
        optics group and shell.
    residual_pixels : torch.Tensor
        ``(G, n_shells)`` ``sum m`` over the same particles and pixels, so
        ``residual_power / residual_pixels`` is the noise power.
    offset_sq : torch.Tensor
        ``()`` posterior-weighted sum of squared absolute shifts.
    n_particles : torch.Tensor
        ``()`` number of particles accumulated.
    log_evidence : torch.Tensor
        ``()`` sum of each particle's log evidence (pose-free term included).
    """

    data: torch.Tensor
    weight: torch.Tensor
    class_mass: torch.Tensor
    residual_power: torch.Tensor
    residual_pixels: torch.Tensor
    offset_sq: torch.Tensor
    n_particles: torch.Tensor
    log_evidence: torch.Tensor

    @classmethod
    def zeros(
        cls,
        projector: Projector,
        n_halves: int,
        n_classes: int,
        n_groups: int,
        device: torch.device | str | None = None,
    ) -> SufficientStats:
        """Empty statistics for ``projector``'s accumulator grid."""
        grid = (n_halves, n_classes, *projector.grid_shape)
        shells = n_shells(projector.box)
        scalar = torch.zeros((), device=device, dtype=torch.float64)
        return cls(
            data=torch.zeros(grid, dtype=torch.complex64, device=device),
            weight=torch.zeros(grid, device=device),
            class_mass=torch.zeros(n_classes, device=device, dtype=torch.float64),
            residual_power=torch.zeros(
                n_groups, shells, device=device, dtype=torch.float64
            ),
            residual_pixels=torch.zeros(
                n_groups, shells, device=device, dtype=torch.float64
            ),
            offset_sq=scalar.clone(),
            n_particles=scalar.clone(),
            log_evidence=scalar.clone(),
        )

    def __add__(self, other: SufficientStats) -> SufficientStats:
        """Field-wise sum."""
        return SufficientStats(
            **{
                f.name: getattr(self, f.name) + getattr(other, f.name)
                for f in fields(self)
            }
        )

    def all_reduce(self) -> SufficientStats:
        """Sum the statistics over processes, if ``torch.distributed`` runs."""
        if dist.is_available() and dist.is_initialized():
            for f in fields(self):
                dist.all_reduce(getattr(self, f.name))
        return self


def accumulate(
    stats: SufficientStats,
    batch: Batch,
    post: Posterior,
    slices: torch.Tensor,
    rotations: torch.Tensor,
    shifts: torch.Tensor,
    projector: Projector,
    fftfreq_max: float,
    log_likelihood_constant: torch.Tensor | None = None,
    min_mass: float = 1e-8,
) -> SufficientStats:
    """Add a batch's posterior-weighted statistics to ``stats`` (in place).

    Parameters
    ----------
    stats : SufficientStats
        The statistics to add to.
    batch : Batch
        The prepared particles.
    post : Posterior
        Their posterior, ``(n, T, K, R)``.
    slices : torch.Tensor
        ``(K, R, F)`` the model slices the posterior was computed with.
    rotations : torch.Tensor
        ``(R, ndim, ndim)`` the scored rotations.
    shifts : torch.Tensor
        ``(T, 2)`` the scored offsets.
    projector : Projector
        Backprojects the slice sums.
    fftfreq_max : float
        Frequency limit of the batch's pixels.
    log_likelihood_constant : torch.Tensor | None
        ``(n,)`` pose-free log-likelihood term, added to the evidence.
    min_mass : float
        Poses whose posterior mass (summed over the batch) is below this are
        not backprojected.

    Returns
    -------
    SufficientStats
        ``stats``, updated.
    """
    gamma = post.weights
    n, n_shifts, n_classes, n_rot = gamma.shape
    b = batch.box
    m = batch.multiplicity
    p = slices.reshape(n_classes * n_rot, -1)  # (K R, F)
    gamma_flat = gamma.reshape(n, n_shifts, n_classes * n_rot)
    gamma_rot = gamma_flat.sum(1)  # (n, K R), shifts summed

    # reconstruction: slice-space sums per half set, then one backprojection
    whitened = batch.unshift(batch.whitened, shifts)  # (n, T, F)
    for half in range(stats.data.shape[0]):
        sel = torch.nonzero(batch.halves == half).squeeze(-1)
        if sel.numel() == 0:
            continue
        g = gamma_flat[sel].reshape(-1, n_classes * n_rot)  # (n_h T, K R)
        y = whitened[sel].reshape(g.shape[0], -1)  # (n_h T, F)
        d = torch.complex(g.T @ y.real, g.T @ y.imag)  # (K R, F)
        w = gamma_rot[sel].T @ batch.weights[sel]  # (K R, F)
        mass = gamma_rot[sel].sum(0).reshape(n_classes, n_rot)
        active = torch.nonzero(mass.amax(0) > min_mass).squeeze(-1)
        if active.numel() == 0:
            continue
        d = d.reshape(n_classes, n_rot, -1)[:, active].transpose(0, 1)
        w = w.reshape(n_classes, n_rot, -1)[:, active].transpose(0, 1)
        full_d = d.new_zeros(active.numel(), n_classes, b * (b // 2 + 1))
        full_w = w.new_zeros(active.numel(), n_classes, b * (b // 2 + 1))
        full_d[..., batch.pixels] = d
        full_w[..., batch.pixels] = w
        data, weight = projector.backproject(
            full_d.reshape(-1, n_classes, b, b // 2 + 1),
            full_w.reshape(-1, n_classes, b, b // 2 + 1),
            rotations[active],
            fftfreq_max=fftfreq_max,
        )
        stats.data[half] += data
        stats.weight[half] += weight

    # noise: posterior-weighted residual power per shell (unwhitened)
    expected = torch.complex(
        gamma_flat.reshape(n * n_shifts, -1) @ p.real,
        gamma_flat.reshape(n * n_shifts, -1) @ p.imag,
    ).reshape(n, n_shifts, -1)  # sum over poses of Gamma P, per shift
    modulated = batch.unshift(batch.ctfs * batch.images, shifts)
    cross = (modulated.conj() * expected).real.sum(1)  # (n, F)
    power = batch.ctfs**2 * (gamma_rot @ (p.abs() ** 2))  # (n, F)
    resid = batch.images.abs() ** 2 - 2 * cross + power
    per_particle = shell_sum(m * resid, batch.shells, b).double()
    pixels = shell_sum(m, batch.shells, b).double().expand(n, -1)
    stats.residual_power.index_add_(0, batch.groups, per_particle)
    stats.residual_pixels.index_add_(0, batch.groups, pixels)

    # class, offset and evidence statistics
    stats.class_mass += gamma.sum(dim=(0, 1, 3)).double()
    total = batch.offsets[:, None, :] + shifts[None]  # (n, T, 2)
    stats.offset_sq += (gamma.sum(dim=(2, 3)) * (total**2).sum(-1)).sum().double()
    stats.n_particles += n
    evidence = post.log_evidence
    if log_likelihood_constant is not None:
        evidence = evidence + log_likelihood_constant
    stats.log_evidence += evidence.sum().double()
    return stats
