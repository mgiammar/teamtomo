"""The model and per-particle state an iteration reads and writes."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ModelState:
    """Everything the M-step estimates.

    Attributes
    ----------
    references : torch.Tensor
        ``(H, K, *(b,) * ndim)`` real references per half set and class.
        ``H`` is 2 for gold-standard refinement, 1 otherwise.
    noise_power : torch.Tensor
        ``(G, n_shells)`` noise power ``E|N(k)|^2`` per optics group and
        shell (see :mod:`torch_refinement_engine.fourier`).
    prior_power : torch.Tensor
        ``(H, K, n_shells)`` prior power ``tau^2`` of each reference.
    class_weights : torch.Tensor
        ``(K,)`` prior probability of each class.
    offset_sigma : float
        Standard deviation (pixels, per axis) of the Gaussian prior on
        particle offsets.
    fftfreq_max : float
        Highest frequency (cycles/pixel) the expectation step uses.
    """

    references: torch.Tensor
    noise_power: torch.Tensor
    prior_power: torch.Tensor
    class_weights: torch.Tensor
    offset_sigma: float
    fftfreq_max: float

    @property
    def n_halves(self) -> int:
        """Number of independent half sets."""
        return int(self.references.shape[0])

    @property
    def n_classes(self) -> int:
        """Number of classes."""
        return int(self.references.shape[1])


@dataclass
class ParticleState:
    """The current pose estimate of every particle.

    Attributes
    ----------
    offsets : torch.Tensor
        ``(n, 2)`` current ``xy`` shifts in pixels; translational searches
        are centred on them.
    rotations : torch.Tensor
        ``(n, ndim, ndim)`` most probable rotation.
    classes : torch.Tensor
        ``(n,)`` most probable class.
    max_posterior : torch.Tensor
        ``(n,)`` posterior probability of the most probable pose.
    halves : torch.Tensor
        ``(n,)`` half set of each particle (all 0 without gold standard).
    """

    offsets: torch.Tensor
    rotations: torch.Tensor
    classes: torch.Tensor
    max_posterior: torch.Tensor
    halves: torch.Tensor

    @classmethod
    def initial(
        cls,
        n: int,
        ndim: int,
        gold_standard: bool = False,
        seed: int = 0,
        device: torch.device | str | None = None,
    ) -> ParticleState:
        """Zero offsets, identity rotations, class 0, random half sets."""
        if gold_standard:
            g = torch.Generator().manual_seed(seed)
            halves = torch.randperm(n, generator=g) % 2
        else:
            halves = torch.zeros(n, dtype=torch.long)
        return cls(
            offsets=torch.zeros(n, 2, device=device),
            rotations=torch.eye(ndim, device=device).expand(n, ndim, ndim).clone(),
            classes=torch.zeros(n, dtype=torch.long, device=device),
            max_posterior=torch.zeros(n, device=device),
            halves=halves.to(device),
        )
