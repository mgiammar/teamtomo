"""Simulated ground-truth particles for validating the engine.

The objects are sums of isotropic Gaussian blobs. Rotating, shifting and
projecting them is analytic (rotate the blob centres; the projection of a 3D
Gaussian along z is a 2D Gaussian with the same width), so the simulated
images use no interpolation and none of the engine's own operators. A
refinement that recovers these poses and maps is therefore checked against
an independent forward model, not against itself.

Conventions
-----------
- Real-space coordinates are pixels from the box centre (pixel ``b // 2``),
  in ``xy`` (2D) or ``xyz`` (3D) order, ``x`` along the last array axis.
- Rotations are *active*: the image at pose ``R`` shows the object rotated
  by ``R`` (then projected along ``z`` in 3D), the convention of
  :func:`torch_fourier_slice.project_3d_to_2d`.
- Shifts are ``xy`` in pixels and are applied after the rotation: the object
  centre moves to ``b // 2 + shift``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch_ctf import calculate_ctf_2d

from .data import ParticleStack
from .fourier import irfft_centered, rfft_centered

if TYPE_CHECKING:
    from collections.abc import Sequence


def _centred_coordinates(
    box: int, ndim: int, device: torch.device | None = None
) -> torch.Tensor:
    """``(*(box,) * ndim, ndim)`` pixel coordinates from the centre, ``xy[z]``."""
    axis = torch.arange(box, dtype=torch.float32, device=device) - box // 2
    grids = torch.meshgrid(*([axis] * ndim), indexing="ij")  # (z,) y, x
    return torch.stack(grids[::-1], dim=-1)  # x, y(, z)


@dataclass
class GaussianBlobs:
    """A sum of isotropic Gaussian blobs, in 2D or 3D.

    Attributes
    ----------
    centers : torch.Tensor
        ``(n_blobs, ndim)`` blob centres in pixels from the box centre.
    sigmas : torch.Tensor
        ``(n_blobs,)`` blob standard deviations in pixels.
    amplitudes : torch.Tensor
        ``(n_blobs,)`` peak values.
    """

    centers: torch.Tensor
    sigmas: torch.Tensor
    amplitudes: torch.Tensor

    @property
    def ndim(self) -> int:
        """Dimensionality of the object (2 or 3)."""
        return int(self.centers.shape[-1])

    @classmethod
    def random(
        cls,
        n_blobs: int,
        ndim: int,
        radius: float,
        sigma_range: tuple[float, float] = (1.5, 3.0),
        amplitude_range: tuple[float, float] = (0.5, 1.0),
        seed: int = 0,
    ) -> GaussianBlobs:
        """Blobs with centres uniform in a ball of ``radius`` pixels."""
        g = torch.Generator().manual_seed(seed)
        direction = torch.randn(n_blobs, ndim, generator=g)
        direction = direction / direction.norm(dim=-1, keepdim=True)
        r = radius * torch.rand(n_blobs, 1, generator=g) ** (1 / ndim)
        lo, hi = sigma_range
        sigmas = lo + (hi - lo) * torch.rand(n_blobs, generator=g)
        lo, hi = amplitude_range
        amplitudes = lo + (hi - lo) * torch.rand(n_blobs, generator=g)
        return cls(direction * r, sigmas, amplitudes)

    def render(self, box: int, device: torch.device | None = None) -> torch.Tensor:
        """The object sampled on a centred ``(box,) * ndim`` grid."""
        coords = _centred_coordinates(box, self.ndim, device)
        out = torch.zeros(coords.shape[:-1], device=device)
        for c, s, a in zip(
            self.centers.to(device),
            self.sigmas.to(device),
            self.amplitudes.to(device),
            strict=True,
        ):
            d2 = ((coords - c) ** 2).sum(dim=-1)
            out += a * torch.exp(-d2 / (2 * s**2))
        return out

    def images(
        self,
        rotations: torch.Tensor,
        shifts: torch.Tensor,
        box: int,
    ) -> torch.Tensor:
        """Rotated (and, in 3D, projected) shifted images, ``(n, box, box)``.

        Parameters
        ----------
        rotations : torch.Tensor
            ``(n, ndim, ndim)`` active rotation matrices.
        shifts : torch.Tensor
            ``(n, 2)`` in-plane shifts in pixels, ``xy``.
        box : int
            Image side in pixels.
        """
        device = rotations.device
        coords = _centred_coordinates(box, 2, device)  # (b, b, 2)
        centers = torch.einsum("nij,bj->nbi", rotations, self.centers.to(device))
        xy = centers[..., :2] + shifts[:, None, :]  # (n, n_blobs, 2)
        sigmas = self.sigmas.to(device)
        amplitudes = self.amplitudes.to(device)
        if self.ndim == 3:  # the line integral of a 3D Gaussian along z
            amplitudes = amplitudes * math.sqrt(2 * math.pi) * sigmas
        out = torch.zeros(rotations.shape[0], box, box, device=device)
        for j in range(self.centers.shape[0]):
            d2 = ((coords[None] - xy[:, None, None, j]) ** 2).sum(dim=-1)
            out += amplitudes[j] * torch.exp(-d2 / (2 * sigmas[j] ** 2))
        return out


def rotation_matrices_2d(angles: torch.Tensor) -> torch.Tensor:
    """``(..., 2, 2)`` counter-clockwise rotations (``xy``) by ``angles`` degrees."""
    a = torch.deg2rad(angles)
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def random_rotations(
    n: int, ndim: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """``(n, ndim, ndim)`` rotations uniform on SO(2) or SO(3)."""
    if ndim == 2:
        angles = 360 * torch.rand(n, generator=generator)
        return rotation_matrices_2d(angles)
    q = torch.randn(n, 4, generator=generator)
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1
            ),
            torch.stack(
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1
            ),
            torch.stack(
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        -2,
    )


def ctf_images(
    defocus: torch.Tensor,
    pixel_size: float,
    box: int,
    astigmatism: torch.Tensor | float = 0.0,
    astigmatism_angle: torch.Tensor | float = 0.0,
    voltage: float = 300.0,
    spherical_aberration: float = 2.7,
    amplitude_contrast: float = 0.07,
) -> torch.Tensor:
    """``(n, box, box // 2 + 1)`` CTFs in the engine's rfft layout.

    ``defocus`` and ``astigmatism`` are in micrometres (positive underfocus),
    the conventions of :func:`torch_ctf.calculate_ctf_2d`.
    """
    ctf = calculate_ctf_2d(
        defocus=defocus,
        astigmatism=astigmatism,
        astigmatism_angle=astigmatism_angle,
        voltage=voltage,
        spherical_aberration=spherical_aberration,
        amplitude_contrast=amplitude_contrast,
        phase_shift=0.0,
        pixel_size=pixel_size,
        image_shape=(box, box),
        rfft=True,
        fftshift=False,
    )
    return ctf.reshape(-1, box, box // 2 + 1).float()


@dataclass
class SimulationTruth:
    """What the simulator knows and the engine should recover.

    Attributes
    ----------
    classes : torch.Tensor
        ``(n,)`` class of each particle.
    rotations : torch.Tensor
        ``(n, ndim, ndim)`` active rotations.
    shifts : torch.Tensor
        ``(n, 2)`` shifts in pixels, ``xy``.
    references : torch.Tensor
        ``(n_classes, *(box,) * ndim)`` noiseless references.
    clean_images : torch.Tensor
        ``(n, box, box)`` images with the CTF applied, before the noise.
    noise_variance : float
        Real-space variance of the white noise per pixel.
    """

    classes: torch.Tensor
    rotations: torch.Tensor
    shifts: torch.Tensor
    references: torch.Tensor
    clean_images: torch.Tensor
    noise_variance: float


def simulate_particles(
    objects: Sequence[GaussianBlobs],
    n_particles: int,
    box: int,
    pixel_size: float = 2.0,
    snr: float = 0.1,
    max_shift: float = 3.0,
    defocus_range: tuple[float, float] = (0.8, 2.0),
    class_weights: Sequence[float] | None = None,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> tuple[ParticleStack, SimulationTruth]:
    """Noisy, CTF-modulated particles of ``objects`` at random poses.

    Parameters
    ----------
    objects : Sequence[GaussianBlobs]
        One object per class, all 2D (for 2D classification) or all 3D.
    n_particles : int
        Number of particles.
    box : int
        Image side in pixels.
    pixel_size : float
        Pixel size in Angstroms (sets the CTF's frequency scale).
    snr : float
        Signal variance over noise variance, the signal being the
        CTF-modulated image averaged over the whole stack.
    max_shift : float
        Shifts are uniform in a disc of this radius (pixels).
    defocus_range : tuple[float, float]
        Defoci are uniform in this range (micrometres).
    class_weights : Sequence[float] | None
        Relative abundance of each class; uniform by default.
    seed : int
        Seed of every random draw.
    device : torch.device | str | None
        Device of the outputs.

    Returns
    -------
    tuple[ParticleStack, SimulationTruth]
        The particles and the ground truth.
    """
    ndim = objects[0].ndim
    if any(o.ndim != ndim for o in objects):
        raise ValueError("all objects must have the same dimensionality")
    g = torch.Generator().manual_seed(seed)
    n_classes = len(objects)
    weights = (
        torch.ones(n_classes)
        if class_weights is None
        else torch.tensor(class_weights, dtype=torch.float32)
    )
    classes = torch.multinomial(weights, n_particles, replacement=True, generator=g)
    rotations = random_rotations(n_particles, ndim, generator=g)
    angle = 2 * math.pi * torch.rand(n_particles, generator=g)
    radius = max_shift * torch.sqrt(torch.rand(n_particles, generator=g))
    shifts = torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], -1)
    lo, hi = defocus_range
    defocus = lo + (hi - lo) * torch.rand(n_particles, generator=g)

    rotations, shifts = rotations.to(device), shifts.to(device)
    classes = classes.to(device)
    images = torch.empty(n_particles, box, box, device=device)
    for k, obj in enumerate(objects):
        idx = torch.nonzero(classes == k).squeeze(-1)
        if idx.numel() > 0:
            images[idx] = obj.images(rotations[idx], shifts[idx], box)
    ctfs = ctf_images(defocus.to(device), pixel_size, box)
    clean = irfft_centered(rfft_centered(images, 2) * ctfs, (box, box))
    noise_variance = float(clean.var(dim=(-2, -1)).mean() / snr)
    noise = torch.randn(n_particles, box, box, generator=g).to(device)
    particles = ParticleStack(
        images=clean + math.sqrt(noise_variance) * noise,
        ctfs=ctfs,
        pixel_size=pixel_size,
    )
    truth = SimulationTruth(
        classes=classes,
        rotations=rotations,
        shifts=shifts,
        references=torch.stack([o.render(box, device=device) for o in objects]),
        clean_images=clean,
        noise_variance=noise_variance,
    )
    return particles, truth
