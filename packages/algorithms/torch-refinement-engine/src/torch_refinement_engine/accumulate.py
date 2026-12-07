"""Sufficient statistics of an expectation step, and their accumulation.

Everything the M-step needs is a sum over particles, so the statistics of
two batches (or two GPUs) add. The posterior-weighted data are first summed
in slice space -- ``D = Gamma^T (S_-s Y)`` and ``W = (sum_s Gamma)^T W``
are matrix multiplies -- into a :class:`SliceSums` that lives for the whole
expectation step, and :func:`backproject_sums` then backprojects each pose
with any posterior mass once per iteration, rather than once per particle
or per batch.

Poses come as columns, (class, rotation) pairs with their slices: all of
them for an exhaustive search, the significant ones for an adaptive one.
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


@dataclass
class SliceSums:
    """Posterior-weighted data and weights per pose, in slice space.

    Attributes
    ----------
    data : torch.Tensor
        ``(H, K, R, F)`` complex ``sum Gamma S_-s Y`` at the kept pixels.
    weight : torch.Tensor
        ``(H, K, R, F)`` ``sum Gamma W``.
    mass : torch.Tensor
        ``(H, K, R)`` posterior mass of each pose.
    pixels : torch.Tensor
        ``(F,)`` flat indices of the pixels in a ``(b, b // 2 + 1)`` rfft.
    """

    data: torch.Tensor
    weight: torch.Tensor
    mass: torch.Tensor
    pixels: torch.Tensor

    @classmethod
    def zeros(
        cls, n_halves: int, n_classes: int, n_rot: int, pixels: torch.Tensor
    ) -> SliceSums:
        """Empty sums over ``pixels``."""
        shape = (n_halves, n_classes, n_rot, pixels.numel())
        device = pixels.device
        return cls(
            data=torch.zeros(shape, dtype=torch.complex64, device=device),
            weight=torch.zeros(shape, device=device),
            mass=torch.zeros(shape[:3], device=device),
            pixels=pixels,
        )


def accumulate_columns(
    stats: SufficientStats,
    sums: SliceSums,
    batch: Batch,
    weights: torch.Tensor,
    column_classes: torch.Tensor,
    column_rotations: torch.Tensor,
    slices: torch.Tensor,
    shifts: torch.Tensor,
    log_evidence: torch.Tensor,
) -> None:
    """Add a batch's posterior-weighted statistics (in place).

    Parameters
    ----------
    stats : SufficientStats
        Receives the noise, class, offset and evidence statistics.
    sums : SliceSums
        Receives the slice-space data and weights; its pixels must be the
        batch's.
    batch : Batch
        The prepared particles.
    weights : torch.Tensor
        ``(n, T, P)`` posterior over shifts and columns.
    column_classes, column_rotations : torch.Tensor
        ``(P,)`` class and rotation index of each column.
    slices : torch.Tensor
        ``(P, F)`` the model slice of each column at the batch's pixels.
    shifts : torch.Tensor
        ``(T, 2)`` the scored offsets.
    log_evidence : torch.Tensor
        ``(n,)`` each particle's log evidence.
    """
    n, n_shifts, n_cols = weights.shape
    b = batch.box
    m = batch.multiplicity
    n_rot = sums.data.shape[2]
    flat_col = column_classes * n_rot + column_rotations  # (P,)
    gamma_rot = weights.sum(1)  # (n, P), shifts summed

    # reconstruction: slice-space sums per half set
    whitened = batch.unshift(batch.whitened_unmasked, shifts)  # (n, T, F)
    for half in range(sums.data.shape[0]):
        sel = torch.nonzero(batch.halves == half).squeeze(-1)
        if sel.numel() == 0:
            continue
        g = weights[sel].reshape(-1, n_cols)  # (n_h T, P)
        y = whitened[sel].reshape(g.shape[0], -1)  # (n_h T, F)
        d = torch.complex(g.T @ y.real, g.T @ y.imag)  # (P, F)
        w = gamma_rot[sel].T @ batch.weights[sel]  # (P, F)
        sums.data[half].view(-1, d.shape[-1]).index_add_(0, flat_col, d)
        sums.weight[half].view(-1, w.shape[-1]).index_add_(0, flat_col, w)
        sums.mass[half].view(-1).index_add_(0, flat_col, gamma_rot[sel].sum(0))

    # noise: posterior-weighted residual power per shell (unwhitened)
    g = weights.reshape(n * n_shifts, n_cols)
    expected = torch.complex(g @ slices.real, g @ slices.imag).reshape(
        n, n_shifts, -1
    )  # sum over columns of Gamma P, per shift
    modulated = batch.unshift(batch.ctfs * batch.images, shifts)
    cross = (modulated.conj() * expected).real.sum(1)  # (n, F)
    power = batch.ctfs**2 * (gamma_rot @ (slices.abs() ** 2))  # (n, F)
    resid = batch.images.abs() ** 2 - 2 * cross + power
    per_particle = shell_sum(m * resid, batch.shells, b).double()
    pixels = shell_sum(m, batch.shells, b).double().expand(n, -1)
    stats.residual_power.index_add_(0, batch.groups, per_particle)
    stats.residual_pixels.index_add_(0, batch.groups, pixels)

    # class, offset and evidence statistics
    stats.class_mass.index_add_(0, column_classes, gamma_rot.sum(0).double())
    total = batch.offsets[:, None, :] + shifts[None]  # (n, T, 2)
    stats.offset_sq += (weights.sum(2) * (total**2).sum(-1)).sum().double()
    stats.n_particles += n
    stats.log_evidence += log_evidence.sum().double()


def backproject_sums(
    stats: SufficientStats,
    sums: SliceSums,
    rotations: torch.Tensor,
    projector: Projector,
    fftfreq_max: float,
    min_mass: float = 1e-8,
    chunk: int = 32,
) -> SufficientStats:
    """Backproject every pose with mass above ``min_mass`` into ``stats``.

    Rotations go ``chunk`` at a time, each carrying all classes.
    """
    b = projector.box
    w = b // 2 + 1
    for half in range(sums.data.shape[0]):
        active = torch.nonzero(sums.mass[half].amax(0) > min_mass).squeeze(-1)
        for start in range(0, active.numel(), chunk):
            rot = active[start : start + chunk]
            d = sums.data[half][:, rot].transpose(0, 1)  # (r, K, F)
            wt = sums.weight[half][:, rot].transpose(0, 1)
            full_d = d.new_zeros(*d.shape[:2], b * w)
            full_w = wt.new_zeros(*wt.shape[:2], b * w)
            full_d[..., sums.pixels] = d
            full_w[..., sums.pixels] = wt
            data, weight = projector.backproject(
                full_d.reshape(*d.shape[:2], b, w),
                full_w.reshape(*d.shape[:2], b, w),
                rotations[rot],
                fftfreq_max=fftfreq_max,
            )
            stats.data[half] += data
            stats.weight[half] += weight
    return stats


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

    The exhaustive case in one call: every (class, rotation) is a column,
    and the batch's slice sums are backprojected straight away.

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
    n, n_shifts, n_classes, n_rot = post.weights.shape
    device = post.weights.device
    sums = SliceSums.zeros(stats.data.shape[0], n_classes, n_rot, batch.pixels)
    cols = torch.arange(n_classes * n_rot, device=device)
    evidence = post.log_evidence
    if log_likelihood_constant is not None:
        evidence = evidence + log_likelihood_constant
    accumulate_columns(
        stats,
        sums,
        batch,
        post.weights.reshape(n, n_shifts, n_classes * n_rot),
        cols // n_rot,
        cols % n_rot,
        slices.reshape(n_classes * n_rot, -1),
        shifts,
        evidence,
    )
    return backproject_sums(stats, sums, rotations, projector, fftfreq_max, min_mass)
