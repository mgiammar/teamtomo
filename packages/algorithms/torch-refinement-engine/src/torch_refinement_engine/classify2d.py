"""2D classification: in-plane rotations of 2D references, regularised EM.

A thin driver over :mod:`torch_refinement_engine.iteration`: it picks the
:class:`~torch_refinement_engine.projectors.Rotate2D` projector, a global
in-plane pose grid and the classification prior (the references' own power
times RELION's ``T``), and raises the frequency limit as the spectral SNR
of the references grows.

Like any EM on a mixture it finds local optima. Classes that empty early
are reseeded (:mod:`torch_refinement_engine.classes`), but a dominant class
can still hold two near-identical references while two small classes share
one; asking for more classes than expected, as is usual in practice, avoids
this. Merging duplicate classes and splitting heterogeneous ones (from a
per-class misfit statistic) would remove it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from .accumulate import SufficientStats, accumulate
from .classes import reseed_small_classes
from .estep import Posterior, prepare_batch
from .grids import PoseGrid, inplane_rotations
from .iteration import expectation, maximisation
from .masks import soft_mask
from .mstep import (
    mean_weight,
    prior_power_from_references,
    reconstruct,
    resolution_shell,
)
from .noise import initial_noise_power
from .projectors import Rotate2D
from .state import ModelState, ParticleState

if TYPE_CHECKING:
    from collections.abc import Callable

    from .data import ParticleStack
    from .projectors import Projector


@dataclass
class ClassificationResult:
    """The outcome of a classification.

    Attributes
    ----------
    model : ModelState
        Final references (``(1, K, b, b)``), noise and prior power, class
        weights and offset prior.
    particles : ParticleState
        Most probable class, rotation and offset of every particle.
    history : list[dict[str, Any]]
        Per-iteration diagnostics.
    """

    model: ModelState
    particles: ParticleState
    history: list[dict[str, Any]] = field(default_factory=list)


def initial_references_2d(
    particles: ParticleStack,
    n_classes: int,
    projector: Projector,
    noise_power: torch.Tensor,
    fftfreq_max: float,
    seed: int = 0,
    batch_size: int = 256,
) -> torch.Tensor:
    """``(K, b, b)`` starting references: averages of random subsets.

    Each particle goes to a random class at a random in-plane rotation, and
    each class is the CTF-corrected average of its members. Rotationally
    blurred and slightly different from one another, they break the
    symmetry between classes without imposing any structure.
    """
    device = particles.device
    n = len(particles)
    g = torch.Generator().manual_seed(seed)
    classes = torch.randint(0, n_classes, (n,), generator=g).to(device)
    angles = (360 * torch.rand(n, generator=g)).to(device)
    rotations = inplane_rotations(1.0, device=device)
    rot_index = (angles.round().long() % rotations.shape[0]).to(device)
    state = ParticleState.initial(n, 2, device=device)
    stats = SufficientStats.zeros(
        projector, 1, n_classes, particles.n_optics_groups, device
    )
    zero_shift = torch.zeros(1, 2, device=device)
    empty = torch.zeros(
        n_classes, rotations.shape[0], 1, dtype=torch.complex64, device=device
    )
    for start in range(0, n, batch_size):
        index = torch.arange(start, min(n, start + batch_size), device=device)
        batch = prepare_batch(particles, index, state, noise_power, fftfreq_max)
        w = torch.zeros(len(index), 1, n_classes, rotations.shape[0], device=device)
        w[torch.arange(len(index)), 0, classes[index], rot_index[index]] = 1.0
        post = Posterior(
            weights=w,
            log_evidence=torch.zeros(len(index), device=device),
            max_posterior=torch.ones(len(index), device=device),
            best=torch.zeros(len(index), 3, dtype=torch.long, device=device),
            n_significant=torch.ones(len(index), device=device),
        )
        slices = empty.expand(-1, -1, batch.pixels.numel())
        accumulate(
            stats, batch, post, slices, rotations, zero_shift, projector, fftfreq_max
        )
    return reconstruct(stats, projector, prior_power=None)[0]


def classify_2d(
    particles: ParticleStack,
    n_classes: int,
    n_iterations: int = 25,
    mask_radius: float | None = None,
    angular_step: float = 6.0,
    max_shift: float | None = None,
    shift_step: float = 1.0,
    initial_resolution: float = 30.0,
    min_initial_shells: int = 8,
    resolution_increment: int = 4,
    tau2_fudge: float = 2.0,
    min_class_weight: float = 0.1,
    reseed_until: float = 0.6,
    batch_size: int = 256,
    seed: int = 0,
    callback: Callable[[int, ClassificationResult], None] | None = None,
) -> ClassificationResult:
    """Classify particles into ``n_classes`` 2D classes.

    Parameters
    ----------
    particles : ParticleStack
        The particles.
    n_classes : int
        Number of classes.
    n_iterations : int
        Number of EM iterations.
    mask_radius : float | None
        Radius (pixels) of the soft circular mask on the references;
        ``0.4 * box`` by default.
    angular_step : float
        In-plane rotation step (degrees).
    max_shift : float | None
        Translational search range (pixels) around each particle's current
        shift; ``0.1 * box`` by default. Also the starting offset prior.
    shift_step : float
        Translational step (pixels).
    initial_resolution : float
        Starting resolution limit in Angstroms.
    min_initial_shells : int
        Lower bound on the starting limit, in Fourier shells. With only a
        few shells the posteriors stay nearly flat, every class blurs into
        the rotational average and one class can absorb the others; this
        matters for small boxes, where 30 A may be only three shells.
    resolution_increment : int
        Shells beyond the last shell with spectral SNR above 1 to include.
    tau2_fudge : float
        RELION's regularisation parameter ``T`` (2 for 2D classification).
    min_class_weight : float
        Classes whose weight falls below ``min_class_weight / n_classes``
        are reseeded by splitting the heaviest class
        (:func:`~torch_refinement_engine.classes.reseed_small_classes`).
    reseed_until : float
        Fraction of the iterations during which classes are reseeded; the
        rest converge undisturbed.
    batch_size : int
        Particles per batch.
    seed : int
        Seed of the starting references and of reseeding.
    callback : Callable[[int, ClassificationResult], None] | None
        Called after every iteration with its index and the current result.

    Returns
    -------
    ClassificationResult
        The references, particle assignments and per-iteration history.
    """
    device = particles.device
    b = particles.box
    mask_radius = 0.4 * b if mask_radius is None else mask_radius
    max_shift = 0.1 * b if max_shift is None else max_shift
    projector = Rotate2D(b)
    mask = soft_mask(b, 2, mask_radius, device=device)
    noise = initial_noise_power(particles, batch_size=4 * batch_size)
    fftfreq = particles.pixel_size / initial_resolution
    fftfreq = min(0.5, max(fftfreq, min_initial_shells / b))
    references = initial_references_2d(
        particles,
        n_classes,
        projector,
        noise,
        fftfreq,
        seed=seed,
        batch_size=batch_size,
    )
    references = (references * mask)[None]
    model = ModelState(
        references=references,
        noise_power=noise,
        prior_power=prior_power_from_references(references, 2, tau2_fudge),
        class_weights=torch.full((n_classes,), 1.0 / n_classes, device=device),
        offset_sigma=max(max_shift, 1.0),
        fftfreq_max=fftfreq,
    )
    state = ParticleState.initial(len(particles), 2, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    grid = PoseGrid.global_2d(angular_step, max_shift, shift_step, device=device)
    result = ClassificationResult(model=model, particles=state)
    for iteration in range(n_iterations):
        stats, summary = expectation(
            particles, state, model, projector, grid, batch_size=batch_size
        )
        maximisation(stats, model, projector, mask=mask)
        model.prior_power = prior_power_from_references(model.references, 2, tau2_fudge)
        reseeded: list[int] = []
        if iteration < reseed_until * n_iterations:
            reseeded = reseed_small_classes(
                model, min_class_weight / n_classes, generator=generator
            )
        ssnr = model.prior_power * mean_weight(stats, projector)  # (1, K, n_shells)
        ssnr = (ssnr[0] * model.class_weights[:, None]).sum(0)
        shell = resolution_shell(ssnr, 1.0)
        model.fftfreq_max = min(0.5, (shell + resolution_increment) / b)
        result.history.append(
            {
                "iteration": iteration,
                "log_evidence": summary.log_evidence,
                "mean_max_posterior": summary.mean_max_posterior,
                "class_changes": summary.class_changes,
                "resolution_shell": shell,
                "fftfreq_max": model.fftfreq_max,
                "class_weights": model.class_weights.tolist(),
                "offset_sigma": model.offset_sigma,
                "reseeded": reseeded,
            }
        )
        if callback is not None:
            callback(iteration, result)
    return result
