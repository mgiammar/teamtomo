"""One expectation-maximisation iteration, from the pieces.

:func:`expectation` runs the E-step over batches of particles (each half
set scored against its own references) and returns the summed statistics;
it also moves every particle to its most probable pose. :func:`maximisation`
turns the statistics into new references and parameters. Drivers
(:mod:`torch_refinement_engine.classify2d`, ...) only choose grids,
priors and schedules around these two calls.

The search is exhaustive on a :class:`~torch_refinement_engine.grids.PoseGrid`
or adaptive on an :class:`~torch_refinement_engine.grids.AdaptiveGrid`
(RELION's adaptive oversampling): every pose of the coarse grid is scored at
a coarse resolution, and the fine children of the coarse poses holding
``adaptive_fraction`` of each particle's posterior mass are scored at full
resolution. The fine poses scored for a batch are the union of its
particles' candidates, each particle's posterior restricted to its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .accumulate import (
    SliceSums,
    SufficientStats,
    accumulate_columns,
    backproject_sums,
)
from .estep import (
    data_log_likelihood_constant,
    gaussian_score,
    posterior,
    posterior_columns,
    prepare_batch,
)
from .fourier import frequency_mask
from .grids import AdaptiveGrid
from .mstep import (
    reconstruct,
    update_class_weights,
    update_noise_power,
    update_offset_sigma,
)

if TYPE_CHECKING:
    from .data import ParticleStack
    from .estep import Batch, Posterior
    from .grids import PoseGrid
    from .projectors import Projector
    from .state import ModelState, ParticleState


@dataclass
class ExpectationSummary:
    """Per-iteration diagnostics of an expectation step.

    Attributes
    ----------
    log_evidence : float
        Sum over particles of the log evidence (pose-free term included).
    mean_max_posterior : float
        Mean of each particle's largest posterior probability.
    class_changes : float
        Fraction of particles whose most probable class changed.
    mean_significant : float
        Mean number of poses kept per particle.
    """

    log_evidence: float
    mean_max_posterior: float
    class_changes: float
    mean_significant: float


def kept_pixels(box: int, fftfreq_max: float, device: torch.device) -> torch.Tensor:
    """Flat rfft indices of the pixels within ``fftfreq_max``, as batches keep."""
    keep = frequency_mask((box, box), fftfreq_max, device=device).reshape(-1)
    return torch.nonzero(keep).squeeze(-1)


def project_pixels(
    projector: Projector,
    prepared: torch.Tensor,
    rotations: torch.Tensor,
    pixels: torch.Tensor,
    fftfreq_max: float,
    chunk: int = 16,
) -> torch.Tensor:
    """``(K, R, F)`` slices of the prepared references at ``pixels`` only."""
    parts = []
    for start in range(0, rotations.shape[0], chunk):
        full = projector.project(
            prepared, rotations[start : start + chunk], fftfreq_max=fftfreq_max
        )  # (r, K, b, w)
        parts.append(full.flatten(-2)[..., pixels].transpose(0, 1))
    return torch.cat(parts, dim=1)


def _adaptive_columns(
    batch: Batch,
    coarse_slices: torch.Tensor,
    fine_slices: torch.Tensor,
    grid: AdaptiveGrid,
    coarse_fftfreq: float,
    log_class: torch.Tensor,
    offset_sigma: float,
    beta: float,
    adaptive_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Posterior, torch.Tensor]:
    """Coarse pass, then the fine children of each particle's significant poses.

    Returns the column classes and rotations, their slices, the fine
    posterior and each particle's number of significant coarse poses.
    """
    coarse = batch.restrict(coarse_fftfreq)
    shifts_c = grid.coarse.shifts
    ll_c = gaussian_score(coarse, coarse_slices, shifts_c)  # (n, Tc, K, Rc)
    post_c = posterior(
        ll_c,
        coarse,
        shifts_c,
        log_class.exp(),
        offset_sigma,
        beta=beta,
        keep_mass=adaptive_fraction,
    )
    significant = post_c.weights > 0  # (n, Tc, K, Rc)
    pairs = torch.nonzero(significant.any(dim=(0, 1)))  # (U, 2) class, coarse rot
    k_u, r_u = pairs.unbind(-1)
    children = grid.rotation_children[r_u]  # (U, 2)
    column_classes = k_u.repeat_interleave(children.shape[1])
    column_rotations = children.reshape(-1)
    allowed = significant[:, grid.shift_parent][:, :, k_u, r_u]  # (n, Tf, U)
    allowed = allowed.repeat_interleave(children.shape[1], dim=-1)  # (n, Tf, P)
    slices = fine_slices[column_classes, column_rotations]  # (P, F)
    shifts_f = grid.fine.shifts
    ll = gaussian_score(batch, slices[None], shifts_f)[:, :, 0]  # (n, Tf, P)
    post = posterior_columns(
        ll,
        batch,
        shifts_f,
        log_class[column_classes],
        offset_sigma,
        beta=beta,
        allowed=allowed,
    )
    return column_classes, column_rotations, slices, post, post_c.n_significant


def expectation(
    particles: ParticleStack,
    particle_state: ParticleState,
    model: ModelState,
    projector: Projector,
    grid: PoseGrid | AdaptiveGrid,
    batch_size: int = 256,
    beta: float = 1.0,
    keep_mass: float | None = None,
    particle_mask: torch.Tensor | None = None,
    coarse_fftfreq_max: float | None = None,
    adaptive_fraction: float = 0.999,
) -> tuple[SufficientStats, ExpectationSummary]:
    """Score every particle, accumulate statistics, update the particle state.

    Parameters
    ----------
    particles : ParticleStack
        The particles.
    particle_state : ParticleState
        Current poses; updated in place to each particle's most probable
        pose (offset plus best grid offset, best rotation and class).
    model : ModelState
        References, noise power, class weights, offset prior and frequency
        limit. Their device is where the work is done; the particles may
        stay in host memory.
    projector : Projector
        Forward/adjoint pair for the references.
    grid : PoseGrid | AdaptiveGrid
        Rotations shared by every particle and offsets from their shifts;
        an :class:`~torch_refinement_engine.grids.AdaptiveGrid` makes the
        search adaptive.
    batch_size : int
        Particles per batch.
    beta : float
        Inverse temperature of the posterior.
    keep_mass : float | None
        Prune each (exhaustive) posterior to the poses holding this much
        mass.
    particle_mask : torch.Tensor | None
        ``(b, b)`` mask applied to the images that are scored (and whose
        residuals give the noise); the unmasked images are reconstructed.
    coarse_fftfreq_max : float | None
        Frequency limit of the coarse pass of an adaptive search (at most the
        model's); the model's by default.
    adaptive_fraction : float
        Posterior mass of the coarse poses whose children are scored.

    Returns
    -------
    tuple[SufficientStats, ExpectationSummary]
        The summed statistics and diagnostics.
    """
    device = model.references.device
    b = particles.box
    fftfreq_max = model.fftfreq_max
    fine = grid.fine if isinstance(grid, AdaptiveGrid) else grid
    rotations = fine.rotations.to(device)
    shifts = fine.shifts.to(device)
    n_rot = rotations.shape[0]
    coarse_fftfreq = min(fftfreq_max, coarse_fftfreq_max or fftfreq_max)
    log_class = torch.log(model.class_weights.to(device).clamp(min=1e-30))
    stats = SufficientStats.zeros(
        projector, model.n_halves, model.n_classes, particles.n_optics_groups, device
    )
    pixels = kept_pixels(b, fftfreq_max, device)
    sums = SliceSums.zeros(model.n_halves, model.n_classes, n_rot, pixels)
    n = len(particles)
    max_post = torch.zeros(n, device=device)
    n_sig = torch.zeros(n, device=device)
    old_classes = particle_state.classes.clone()
    for half in range(model.n_halves):
        members = torch.nonzero(particle_state.halves == half).squeeze(-1)
        if members.numel() == 0:
            continue
        prepared = projector.prepare(model.references[half])
        fine_slices = project_pixels(
            projector, prepared, rotations, pixels, fftfreq_max
        )
        if isinstance(grid, AdaptiveGrid):
            coarse_slices = project_pixels(
                projector,
                prepared,
                grid.coarse.rotations.to(device),
                kept_pixels(b, coarse_fftfreq, device),
                coarse_fftfreq,
            )
        del prepared
        all_cols = torch.arange(model.n_classes * n_rot, device=device)
        for start in range(0, members.numel(), batch_size):
            index = members[start : start + batch_size]
            batch = prepare_batch(
                particles,
                index,
                particle_state,
                model.noise_power,
                fftfreq_max,
                mask=particle_mask,
                device=device,
            )
            if isinstance(grid, AdaptiveGrid):
                col_k, col_r, slices, post, significant = _adaptive_columns(
                    batch,
                    coarse_slices,
                    fine_slices,
                    grid,
                    coarse_fftfreq,
                    log_class,
                    model.offset_sigma,
                    beta,
                    adaptive_fraction,
                )
            else:
                col_k, col_r = all_cols // n_rot, all_cols % n_rot
                slices = fine_slices.reshape(-1, fine_slices.shape[-1])
                ll = gaussian_score(batch, fine_slices, shifts)
                post = posterior_columns(
                    ll.reshape(len(index), shifts.shape[0], -1),
                    batch,
                    shifts,
                    log_class[col_k],
                    model.offset_sigma,
                    beta=beta,
                    keep_mass=keep_mass,
                )
                significant = post.n_significant
            evidence = post.log_evidence + data_log_likelihood_constant(batch)
            accumulate_columns(
                stats, sums, batch, post.weights, col_k, col_r, slices, shifts, evidence
            )
            best_t, best_p = post.best.unbind(-1)
            particle_state.offsets[index] = batch.offsets + shifts[best_t]
            particle_state.rotations[index] = rotations[col_r[best_p]]
            particle_state.classes[index] = col_k[best_p]
            max_post[index] = post.max_posterior
            n_sig[index] = significant.float()
    backproject_sums(stats, sums, rotations, projector, fftfreq_max)
    summary = ExpectationSummary(
        log_evidence=float(stats.log_evidence.item()),
        mean_max_posterior=float(max_post.mean().item()),
        class_changes=float(
            (particle_state.classes != old_classes).float().mean().item()
        ),
        mean_significant=float(n_sig.mean().item()),
    )
    particle_state.max_posterior = max_post
    return stats.all_reduce(), summary


def maximisation(
    stats: SufficientStats,
    model: ModelState,
    projector: Projector,
    mask: torch.Tensor | None = None,
    min_shell: int = 0,
) -> torch.Tensor:
    """Update ``model`` in place from ``stats``; return the unmasked references.

    Reconstructs with the model's current prior power, then updates the
    noise power, class weights and offset prior. The prior power itself is
    left to the driver (it depends on classification vs. gold standard).
    ``mask``, if given, multiplies the stored references; shells below
    ``min_shell`` are reconstructed without the prior.
    """
    references = reconstruct(stats, projector, model.prior_power, min_shell)
    model.references = references if mask is None else references * mask
    model.noise_power = update_noise_power(model.noise_power, stats)
    model.class_weights = update_class_weights(stats)
    model.offset_sigma = update_offset_sigma(stats)
    return references
