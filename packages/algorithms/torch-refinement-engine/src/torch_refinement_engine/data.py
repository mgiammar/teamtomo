"""Particle data handed to the engine."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class ParticleStack:
    """Particle images with their CTFs.

    Attributes
    ----------
    images : torch.Tensor
        ``(n, b, b)`` real particle images, centred on pixel ``b // 2``.
    ctfs : torch.Tensor
        ``(n, b, b // 2 + 1)`` real CTFs in the engine's rfft layout (DC at
        the origin, see :mod:`torch_refinement_engine.fourier`).
    pixel_size : float
        Pixel size in Angstroms.
    optics_groups : torch.Tensor
        ``(n,)`` integer optics group of each particle; each group has its
        own noise power spectrum. Defaults to a single group.
    """

    images: torch.Tensor
    ctfs: torch.Tensor
    pixel_size: float
    optics_groups: torch.Tensor = field(default_factory=lambda: torch.empty(0))

    def __post_init__(self) -> None:
        """Check the shapes and default to a single optics group."""
        n, h, w = self.images.shape
        if h != w:
            raise ValueError(f"images must be square, got {tuple(self.images.shape)}")
        if self.ctfs.shape != (n, h, w // 2 + 1):
            raise ValueError(
                f"ctfs must be (n, b, b // 2 + 1) = {(n, h, w // 2 + 1)}, "
                f"got {tuple(self.ctfs.shape)}"
            )
        if self.optics_groups.numel() == 0:
            self.optics_groups = torch.zeros(
                n, dtype=torch.long, device=self.images.device
            )
        if self.optics_groups.shape != (n,):
            raise ValueError("optics_groups must hold one entry per image")

    def __len__(self) -> int:
        """Number of particles."""
        return int(self.images.shape[0])

    @property
    def box(self) -> int:
        """Side of the particle images in pixels."""
        return int(self.images.shape[-1])

    @property
    def n_optics_groups(self) -> int:
        """Number of optics groups (the highest group index plus one)."""
        return int(self.optics_groups.max().item()) + 1

    @property
    def device(self) -> torch.device:
        """Device of the images."""
        return self.images.device

    def subset(self, index: torch.Tensor | slice) -> ParticleStack:
        """The particles at ``index``."""
        return ParticleStack(
            images=self.images[index],
            ctfs=self.ctfs[index],
            pixel_size=self.pixel_size,
            optics_groups=self.optics_groups[index],
        )

    def to(self, device: torch.device | str) -> ParticleStack:
        """A copy of the stack on ``device``."""
        return ParticleStack(
            images=self.images.to(device),
            ctfs=self.ctfs.to(device),
            pixel_size=self.pixel_size,
            optics_groups=self.optics_groups.to(device),
        )
