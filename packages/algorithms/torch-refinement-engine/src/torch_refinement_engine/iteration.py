"""One expectation-maximisation iteration, from the pieces.

:func:`expectation` runs the E-step over batches of particles (each half
set scored against its own references) and returns the summed statistics;
it also moves every particle to its most probable pose. :func:`maximisation`
turns the statistics into new references and parameters. Drivers
(:mod:`torch_refinement_engine.classify2d`, ...) only choose grids,
priors and schedules around these two calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .accumulate import SufficientStats, accumulate
from .estep import (
    data_log_likelihood_constant,
    gaussian_score,
    posterior,
    prepare_batch,
)
from .mstep import (
    reconstruct,
    update_class_weights,
    update_noise_power,
    update_offset_sigma,
)

if TYPE_CHECKING:
    from .data import ParticleStack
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


def expectation(
    particles: ParticleStack,
    particle_state: ParticleState,
    model: ModelState,
    projector: Projector,
    grid: PoseGrid,
    batch_size: int = 256,
    beta: float = 1.0,
    keep_mass: float | None = None,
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
        limit.
    projector : Projector
        Forward/adjoint pair for the references.
    grid : PoseGrid
        Rotations shared by every particle and offsets from their shifts.
    batch_size : int
        Particles per batch.
    beta : float
        Inverse temperature of the posterior.
    keep_mass : float | None
        Prune each posterior to the poses holding this much mass.

    Returns
    -------
    tuple[SufficientStats, ExpectationSummary]
        The summed statistics and diagnostics.
    """
    device = particles.device
    fftfreq_max = model.fftfreq_max
    stats = SufficientStats.zeros(
        projector, model.n_halves, model.n_classes, particles.n_optics_groups, device
    )
    rotations = grid.rotations.to(device)
    shifts = grid.shifts.to(device)
    n = len(particles)
    max_post = torch.zeros(n, device=device)
    n_sig = torch.zeros(n, device=device)
    old_classes = particle_state.classes.clone()
    for half in range(model.n_halves):
        members = torch.nonzero(particle_state.halves == half).squeeze(-1)
        if members.numel() == 0:
            continue
        prepared = projector.prepare(model.references[half])
        full = projector.project(prepared, rotations, fftfreq_max=fftfreq_max)
        full = full.transpose(0, 1)  # (K, R, b, w)
        for start in range(0, members.numel(), batch_size):
            index = members[start : start + batch_size]
            batch = prepare_batch(
                particles, index, particle_state, model.noise_power, fftfreq_max
            )
            slices = batch.take(full)
            ll = gaussian_score(batch, slices, shifts)
            post = posterior(
                ll,
                batch,
                shifts,
                model.class_weights.to(device),
                model.offset_sigma,
                beta=beta,
                keep_mass=keep_mass,
            )
            accumulate(
                stats,
                batch,
                post,
                slices,
                rotations,
                shifts,
                projector,
                fftfreq_max,
                log_likelihood_constant=data_log_likelihood_constant(batch),
            )
            best_t, best_k, best_r = post.best.unbind(-1)
            particle_state.offsets[index] = batch.offsets + shifts[best_t]
            particle_state.rotations[index] = rotations[best_r]
            particle_state.classes[index] = best_k
            max_post[index] = post.max_posterior
            n_sig[index] = post.n_significant.float()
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
) -> torch.Tensor:
    """Update ``model`` in place from ``stats``; return the unmasked references.

    Reconstructs with the model's current prior power, then updates the
    noise power, class weights and offset prior. The prior power itself is
    left to the driver (it depends on classification vs. gold standard).
    ``mask``, if given, multiplies the stored references.
    """
    references = reconstruct(stats, projector, model.prior_power)
    model.references = references if mask is None else references * mask
    model.noise_power = update_noise_power(model.noise_power, stats)
    model.class_weights = update_class_weights(stats)
    model.offset_sigma = update_offset_sigma(stats)
    return references
