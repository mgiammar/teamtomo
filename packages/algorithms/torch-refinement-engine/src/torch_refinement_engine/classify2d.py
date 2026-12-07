"""2D classification: in-plane rotations of 2D references, regularised EM.

A thin driver over :mod:`torch_refinement_engine.iteration`: it picks the
:class:`~torch_refinement_engine.projectors.Rotate2D` projector, a global
in-plane pose grid and the classification prior (the references' own power
times RELION's ``T``), and follows RELION 5's EM schedule for the frequency
limit:

- the starting references are averages of random subsets at random
  in-plane angles, reconstructed to 0.07 cycles/pixel, replaced by smooth
  random blobs and masked (``initialiseReferences``), and the starting
  spectral SNR of class ``k`` is ``n_k / sigma2 * T * P_k``
  (``MlModel::initialiseDataVersusPrior``);
- every iteration the prior power is ``T`` times the power of the current
  (masked, centred) references, and after the M-step the spectral SNR is
  that prior times the accumulated weight ``sum C^2 / sigma2``
  (``BackProjector::updateSSNRarrays``);
- the next limit is the last shell with SNR at least 1 in the best class,
  at least ``minres_map`` (5) shells, plus ``incr_size`` (10) shells
  (``updateCurrentResolution``, ``updateImageSizeAndResolutionPointers``);
- shells below ``minres_map`` are reconstructed without the prior, the DC
  term is left out of the scores, particles are scored through a soft
  circular mask and references are masked and centred
  (``--flatten_solvent --zero_mask --center_classes``).

Like any EM on a mixture it finds local optima. Classes that empty early
are reseeded (:mod:`torch_refinement_engine.classes`; RELION does not),
but a dominant class can still hold two near-identical references while two
small classes share one; asking for more classes than expected, as is
usual in practice, avoids this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from .accumulate import SufficientStats, accumulate
from .classes import centre_classes, reseed_small_classes
from .estep import Posterior, prepare_batch
from .grids import AdaptiveGrid, PoseGrid, inplane_rotations
from .iteration import expectation, maximisation
from .masks import soft_mask
from .mstep import (
    _power_spectrum,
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
    mask: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(K, b, b)`` starting references and ``(K,)`` class sizes.

    Each particle goes to a random class at a random in-plane rotation, and
    each class is the CTF-corrected average of its members. Rotationally
    blurred and slightly different from one another, they break the
    symmetry between classes without imposing any structure. ``mask`` is
    the particle mask (it only affects the noise statistics). Computed on
    ``device``, the stack's by default.
    """
    device = particles.device if device is None else torch.device(device)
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
        batch = prepare_batch(
            particles, index, state, noise_power, fftfreq_max, mask=mask, device=device
        )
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
    references = reconstruct(stats, projector, prior_power=None)[0]
    return references, stats.class_mass.float()


def blob_references(
    averages: torch.Tensor,
    diameter: float,
    n_blobs: int = 40,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """RELION's blob starting references (``--init_blobs``, its 2D default).

    Each class becomes two sums of ``n_blobs`` Gaussians,
    ``exp(-(r * 10 / diameter)^2)``, centred at normal draws of standard
    deviation ``diameter / 7`` about the box centre, each weighted by the
    absolute value of the class's random-subset average at its centre; the
    reference is the first minus half the second, scaled to the average's
    standard deviation (RELION's ``make_blobs_2d``). Smooth and
    featureless, they start the classification at low resolution.

    Parameters
    ----------
    averages : torch.Tensor
        ``(K, b, b)`` random-subset averages.
    diameter : float
        Particle diameter in pixels.
    n_blobs : int
        Gaussians per sum.
    generator : torch.Generator | None
        Random generator on the averages' device.

    Returns
    -------
    torch.Tensor
        ``(K, b, b)`` blob references (unmasked).
    """
    k, b = averages.shape[0], averages.shape[-1]
    device = averages.device
    axis = torch.arange(b, dtype=averages.dtype, device=device)
    sigma_inv = 10.0 / diameter

    def blobs() -> torch.Tensor:
        centres = (
            torch.randn(k, n_blobs, 2, generator=generator, device=device)
            * (diameter / 7)
            + b / 2
        )  # (K, N, 2) xy
        x, y = centres.unbind(-1)
        inside = (x >= 0) & (y >= 0) & (x < b) & (y < b)
        ix, iy = x.long().clamp(0, b - 1), y.long().clamp(0, b - 1)
        amp = averages[torch.arange(k, device=device)[:, None], iy, ix].abs() * inside
        gx = torch.exp(-(((axis[None, None] - x[..., None]) * sigma_inv) ** 2))
        gy = torch.exp(-(((axis[None, None] - y[..., None]) * sigma_inv) ** 2))
        return torch.einsum("kn,kny,knx->kyx", amp, gy, gx)

    positive, negative = blobs(), blobs()
    refs = positive - negative / 2
    scale = averages.std(dim=(-2, -1)) / refs.std(dim=(-2, -1)).clamp(min=1e-30)
    return refs * scale[:, None, None]


def resolution_limit(
    ssnr: torch.Tensor, min_shell: int = 5, increment: int = 10
) -> tuple[int, float]:
    """RELION's next frequency limit from per-class spectral SNRs.

    Parameters
    ----------
    ssnr : torch.Tensor
        ``(K, n_shells)`` spectral SNR of each class.
    min_shell : int
        Lowest resolution shell (``minres_map``).
    increment : int
        Shells beyond the resolution to include (``incr_size``).

    Returns
    -------
    tuple[int, float]
        The resolution shell (the last shell with SNR at least 1, best
        class, at least ``min_shell``) and the frequency limit in
        cycles/pixel, ``(shell + increment) / b`` capped at Nyquist.
    """
    n_shells = ssnr.shape[-1]
    box = 2 * (n_shells - 1)
    shell = max([resolution_shell(s, 1.0) for s in ssnr] + [min_shell])
    shell = min(shell, n_shells - 2)  # RELION searches below Nyquist
    return shell, min(0.5, (shell + increment) / box)


def classify_2d(
    particles: ParticleStack,
    n_classes: int,
    n_iterations: int = 25,
    particle_diameter: float | None = None,
    mask_edge: float = 5.0,
    angular_step: float = 6.0,
    max_shift: float = 5.0,
    shift_step: float = 2.0,
    oversampling: bool = True,
    adaptive_fraction: float = 0.999,
    tau2_fudge: float = 2.0,
    incr_size: int = 10,
    min_resolution_shell: int = 5,
    centre: bool = False,
    blob_init: bool = True,
    min_class_weight: float = 0.1,
    reseed_until: float = 0.6,
    batch_size: int = 256,
    seed: int = 0,
    device: torch.device | str | None = None,
    callback: Callable[[int, ClassificationResult], None] | None = None,
) -> ClassificationResult:
    """Classify particles into ``n_classes`` 2D classes.

    The defaults follow ``relion_refine`` 2D classification (EM) as in
    RELION's benchmark: ``--tau2_fudge 2 --iter 25 --flatten_solvent
    --zero_mask --oversampling 1 --psi_step 6 --offset_range 5
    --offset_step 2``, i.e. an adaptive search with coarse steps of 6
    degrees and 2 pixels and fine steps of 3 degrees and 1 pixel.

    Parameters
    ----------
    particles : ParticleStack
        The particles.
    n_classes : int
        Number of classes.
    n_iterations : int
        Number of EM iterations.
    particle_diameter : float | None
        Diameter (Angstroms) of the soft circular mask on particles and
        references; by default the box less ``mask_edge``, as RELION.
    mask_edge : float
        Width (pixels) of the mask's raised-cosine edge, outside the
        diameter (``--maskedge``).
    angular_step : float
        In-plane rotation step (degrees); the coarse step if
        ``oversampling``, the fine one being half of it.
    max_shift : float
        Translational search range (pixels) around each particle's current
        shift (``--offset_range``); also the starting offset prior and the
        largest shift :func:`~torch_refinement_engine.classes.centre_classes`
        applies.
    shift_step : float
        Translational step (pixels); the coarse step if ``oversampling``.
    oversampling : bool
        Adaptive search (RELION's ``--oversampling 1``): score the coarse
        grid at the resolution its angular step can resolve,
        ``(angular_step / 360) * pi * diameter / 1.5``, and the fine
        children of the coarse poses holding ``adaptive_fraction`` of the
        posterior at the full limit. Otherwise every pose of the
        ``angular_step``/``shift_step`` grid is scored at the full limit.
    adaptive_fraction : float
        Posterior mass of the coarse poses refined (``--adaptive_fraction``).
    tau2_fudge : float
        RELION's regularisation parameter ``T``.
    incr_size : int
        Shells beyond the resolution to include in the next iteration.
    min_resolution_shell : int
        Lowest resolution shell; shells below it are not regularised
        (``minres_map``).
    centre : bool
        Centre the references on their centre of mass every iteration
        (``--center_classes``).
    blob_init : bool
        Replace the random-subset averages by :func:`blob_references`
        (RELION 4+'s default for 2D).
    min_class_weight : float
        Classes whose weight falls below ``min_class_weight / n_classes``
        are reseeded by splitting the heaviest class
        (:func:`~torch_refinement_engine.classes.reseed_small_classes`);
        0 turns this off, as in RELION.
    reseed_until : float
        Fraction of the iterations during which classes are reseeded; the
        rest converge undisturbed.
    batch_size : int
        Particles per batch.
    seed : int
        Seed of the starting references and of reseeding.
    device : torch.device | str | None
        Where to compute, the stack's device by default; a stack in host
        memory is moved to it a batch at a time.
    callback : Callable[[int, ClassificationResult], None] | None
        Called after every iteration with its index and the current result.

    Returns
    -------
    ClassificationResult
        The references, particle assignments and per-iteration history.
    """
    device = particles.device if device is None else torch.device(device)
    b = particles.box
    if particle_diameter is None:
        radius = (b - mask_edge) / 2
    else:
        radius = particle_diameter / (2 * particles.pixel_size)
    projector = Rotate2D(b)
    mask = soft_mask(b, 2, radius, edge=mask_edge, device=device)
    # RELION's coarse_size: what the coarse angular step can resolve
    coarse_resolution = (angular_step / 360) * torch.pi * 2 * radius / 1.5  # px
    coarse_fftfreq = min(0.5, 1.0 / coarse_resolution)
    noise = initial_noise_power(
        particles, batch_size=4 * batch_size, mask=mask, device=device
    )
    references, sizes = initial_references_2d(
        particles,
        n_classes,
        projector,
        noise,
        0.07,
        seed=seed,
        batch_size=batch_size,
        mask=mask,
        device=device,
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    if blob_init:
        references = blob_references(references, 2 * radius, generator=generator)
    references = (references * mask)[None]
    # starting SNR n_k / sigma2 * T * P_k (initialiseDataVersusPrior; RELION
    # halves both spectra, its sigma2 being per real and imaginary part)
    group_sizes = torch.bincount(
        particles.optics_groups.to(device), minlength=particles.n_optics_groups
    ).float()
    sigma2 = (noise * group_sizes[:, None]).sum(0) / group_sizes.sum()
    power = _power_spectrum(references[0], 2)  # (K, n_shells)
    ssnr = sizes[:, None] / sigma2.clamp(min=1e-30) * tau2_fudge * power
    shell, fftfreq = resolution_limit(ssnr, min_resolution_shell, incr_size)
    model = ModelState(
        references=references,
        noise_power=noise,
        prior_power=prior_power_from_references(references, 2, tau2_fudge),
        class_weights=torch.full((n_classes,), 1.0 / n_classes, device=device),
        offset_sigma=max(max_shift, 1.0),
        fftfreq_max=fftfreq,
    )
    state = ParticleState.initial(len(particles), 2, device=device)
    grid: PoseGrid | AdaptiveGrid
    if oversampling:
        grid = AdaptiveGrid.inplane(angular_step, max_shift, shift_step, device=device)
    else:
        grid = PoseGrid.global_2d(angular_step, max_shift, shift_step, device=device)
    result = ClassificationResult(model=model, particles=state)
    for iteration in range(n_iterations):
        model.prior_power = prior_power_from_references(model.references, 2, tau2_fudge)
        fftfreq_used = model.fftfreq_max
        stats, summary = expectation(
            particles,
            state,
            model,
            projector,
            grid,
            batch_size=batch_size,
            particle_mask=mask,
            coarse_fftfreq_max=coarse_fftfreq,
            adaptive_fraction=adaptive_fraction,
        )
        maximisation(stats, model, projector, mask=mask, min_shell=min_resolution_shell)
        ssnr = (model.prior_power * mean_weight(stats, projector))[0]  # (K, n_shells)
        shell, model.fftfreq_max = resolution_limit(
            ssnr, min_resolution_shell, incr_size
        )
        if centre:
            model.references = centre_classes(model.references, max_shift) * mask
        reseeded: list[int] = []
        if min_class_weight > 0 and iteration < reseed_until * n_iterations:
            model.prior_power = prior_power_from_references(
                model.references, 2, tau2_fudge
            )
            reseeded = reseed_small_classes(
                model, min_class_weight / n_classes, generator=generator
            )
        result.history.append(
            {
                "iteration": iteration,
                "log_evidence": summary.log_evidence,
                "mean_max_posterior": summary.mean_max_posterior,
                "mean_significant": summary.mean_significant,
                "class_changes": summary.class_changes,
                "fftfreq_used": fftfreq_used,
                "resolution_shell": shell,
                "resolution": b * particles.pixel_size / max(shell, 1),
                "fftfreq_max": model.fftfreq_max,
                "class_weights": model.class_weights.tolist(),
                "offset_sigma": model.offset_sigma,
                "reseeded": reseeded,
            }
        )
        if callback is not None:
            callback(iteration, result)
    return result
