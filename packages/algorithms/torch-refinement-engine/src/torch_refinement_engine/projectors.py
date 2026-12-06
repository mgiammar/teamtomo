"""Projectors: the forward operator ``A`` and its adjoint ``A^T``.

A projector turns references into the 2D rfft "slices" particles are
compared with, and splats weighted slices back into Fourier accumulators.
2D classification and 3D refinement differ only in the projector they use:

- :class:`Rotate2D` -- 2D references, rotated in-plane;
- :class:`CentralSlice3D` -- 3D references, central slices
  (:mod:`torch_fourier_slice`).

Shared conventions
------------------
- References are real ``(K, *(b,) * ndim)``, centred on pixel ``b // 2``.
- Slices are ``(R, K, b, b // 2 + 1)`` complex, in the layout of
  :mod:`torch_refinement_engine.fourier`: the slice for rotation ``R`` is the
  DFT of the image of the reference rotated by ``R`` (active), projected
  along ``z`` in 3D.
- References are padded ``pad``-fold before their transform, and divided by
  the linear-interpolation gridding correction, so sampling them is accurate;
  accumulators live on the same padded grid.
- :meth:`backproject` returns a data accumulator ``sum kernel * slice`` and
  a weight accumulator ``sum kernel * weight`` with every Hermitian pair of
  a slice counted once, the convention of
  :func:`torch_fourier_slice.insert_central_slices_rfft_3d`, so
  ``data / weight`` is a reconstruction.
- :attr:`oversampling` is ``(padded side / b) ** ndim``: the factor by which
  padding dilutes the weight per accumulator pixel, which a regularised
  reconstruction must apply to its ``1 / tau^2`` term.
"""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F
from torch_fourier_slice import (
    extract_central_slices_rfft_3d_multichannel,
    insert_central_slices_rfft_3d_multichannel,
)
from torch_image_interpolation import insert_into_image_2d, sample_image_2d

from .fourier import (
    frequency_radius,
    irfft_centered,
    linear_gridding_correction,
    rfft_centered,
    rfft_multiplicity,
    shell_index,
)


def _padded_side(box: int, pad: float) -> int:
    if pad < 1.0:
        raise ValueError(f"pad must be >= 1, got {pad}")
    return round(box * pad)


def _pad(x: torch.Tensor, side: int, ndim: int) -> torch.Tensor:
    """Zero-pad the last ``ndim`` dims to ``side``, centre on centre."""
    b = x.shape[-1]
    before = side // 2 - b // 2
    after = side - b - before
    return F.pad(x, [before, after] * ndim)


def _crop(x: torch.Tensor, side: int, ndim: int) -> torch.Tensor:
    """Inverse of :func:`_pad`."""
    p = x.shape[-1]
    start = p // 2 - side // 2
    for d in range(-ndim, 0):
        x = x.narrow(d, start, side)
    return x


class Projector(Protocol):
    """The forward/adjoint pair a refinement needs."""

    box: int
    ndim: int
    padded_side: int

    @property
    def oversampling(self) -> float:
        """``(padded_side / box) ** ndim``, see the module docstring."""
        ...

    @property
    def grid_shape(self) -> tuple[int, ...]:
        """Shape of a prepared reference / accumulator (per class)."""
        ...

    def prepare(self, references: torch.Tensor) -> torch.Tensor:
        """Real references ``(K, ...)`` to their padded Fourier form."""
        ...

    def project(
        self,
        prepared: torch.Tensor,
        rotations: torch.Tensor,
        fftfreq_max: float = 0.5,
    ) -> torch.Tensor:
        """``(R, K, b, b // 2 + 1)`` slices at ``rotations``."""
        ...

    def backproject(
        self,
        slices: torch.Tensor,
        weights: torch.Tensor,
        rotations: torch.Tensor,
        fftfreq_max: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Splat slices and weights into ``(K, *grid)`` accumulators."""
        ...

    def to_real(self, fourier: torch.Tensor) -> torch.Tensor:
        """A ``(K, *grid)`` Fourier accumulator ratio to real references."""
        ...

    def grid_shells(self, device: torch.device | None = None) -> torch.Tensor:
        """Shell (in image pixels) of each accumulator pixel."""
        ...


class Rotate2D:
    """In-plane rotation of 2D references.

    Prepared references and accumulators are *full* (not rfft) 2D transforms
    with DC at the centre pixel, ``(K, p, p)``: a rotated rfft pixel can land
    anywhere in the plane, and a full grid needs no Hermitian folding. The
    adjoint splats each slice pixel at its rotated position and its Hermitian
    mate at the opposite one, so the accumulators stay Hermitian.

    Parameters
    ----------
    box : int
        Side of the particle images.
    pad : float
        Fourier oversampling of the references (2 by default).
    """

    ndim = 2

    def __init__(self, box: int, pad: float = 2.0) -> None:
        self.box = box
        self.padded_side = _padded_side(box, pad)

    @property
    def oversampling(self) -> float:
        """``(padded_side / box) ** 2``."""
        return float((self.padded_side / self.box) ** 2)

    @property
    def grid_shape(self) -> tuple[int, ...]:
        """``(p, p)``."""
        return (self.padded_side, self.padded_side)

    def prepare(self, references: torch.Tensor) -> torch.Tensor:
        """``(K, b, b)`` real to ``(K, p, p)`` centred full transforms."""
        p = self.padded_side
        x = _pad(references, p, 2)
        x = x / linear_gridding_correction(p, 2, device=x.device)
        x = torch.fft.ifftshift(x, dim=(-2, -1))
        return torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))

    def _slice_pixels(
        self, fftfreq_max: float, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Kept rfft pixels: flat index, ``xy`` frequency, Hermitian scale.

        Frequencies are in image pixels; the scale is 1/2 on the self-paired
        columns so every Hermitian pair counts once.
        """
        b = self.box
        scale_up = self.padded_side / b
        ky = torch.fft.fftfreq(b, d=1.0 / b, device=device)
        kx = torch.arange(b // 2 + 1, device=device, dtype=torch.float32)
        k = torch.stack(torch.meshgrid(kx, ky, indexing="xy"), dim=-1)  # (b, w, xy)
        radius = frequency_radius((b, b), device=device) * b
        # rotated samples must stay inside the padded grid
        limit = min(fftfreq_max * b, (self.padded_side // 2 - 1) / scale_up)
        keep = (radius <= limit + 1e-6).reshape(-1)
        index = torch.nonzero(keep).squeeze(-1)
        pair_scale = 0.5 * rfft_multiplicity((b, b), device=device).reshape(-1)
        return index, k.reshape(-1, 2)[index], pair_scale[index]

    def _coordinates(self, k: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
        """``(R, n, yx)`` grid positions of frequencies ``k`` rotated by ``R``.

        The image of a reference rotated by ``R`` has the transform
        ``F(R^T k)``.
        """
        q = torch.einsum("rji,nj->rni", rotations, k) * (self.padded_side / self.box)
        return q.flip(-1) + self.padded_side // 2

    def project(
        self,
        prepared: torch.Tensor,
        rotations: torch.Tensor,
        fftfreq_max: float = 0.5,
    ) -> torch.Tensor:
        """``(R, K, b, b // 2 + 1)`` slices of the rotated references."""
        b, n_classes = self.box, prepared.shape[0]
        index, k, _ = self._slice_pixels(fftfreq_max, prepared.device)
        coords = self._coordinates(k, rotations.to(prepared.device))
        channels = torch.cat([prepared.real, prepared.imag], dim=0)  # (2K, p, p)
        samples = sample_image_2d(channels, coords)  # (R, n, 2K)
        values = torch.complex(samples[..., :n_classes], samples[..., n_classes:])
        out = values.new_zeros(rotations.shape[0], n_classes, b * (b // 2 + 1))
        out[:, :, index] = values.transpose(1, 2)
        return out.reshape(rotations.shape[0], n_classes, b, b // 2 + 1)

    def backproject(
        self,
        slices: torch.Tensor,
        weights: torch.Tensor,
        rotations: torch.Tensor,
        fftfreq_max: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Splat ``(R, K, b, b // 2 + 1)`` slices and weights into ``(K, p, p)``."""
        p = self.padded_side
        n_rot, n_classes = slices.shape[:2]
        index, k, pair_scale = self._slice_pixels(fftfreq_max, slices.device)
        coords = self._coordinates(k, rotations.to(slices.device))  # (R, n, 2)
        mates = 2 * (p // 2) - coords  # the Hermitian mate at -q
        values = slices.reshape(n_rot, n_classes, -1)[:, :, index] * pair_scale
        w = weights.reshape(n_rot, n_classes, -1)[:, :, index].float() * pair_scale
        # channels: real (K), imaginary (K), weight (K); the mate is conjugated
        front = torch.cat([values.real, values.imag, w], dim=1)
        back = torch.cat([values.real, -values.imag, w], dim=1)
        data = torch.cat([front, back], dim=-1).transpose(1, 2)  # (R, 2n, 3K)
        positions = torch.cat([coords, mates], dim=1)  # (R, 2n, 2)
        grid = slices.real.new_zeros(3 * n_classes, p, p)
        grid, _ = insert_into_image_2d(data.contiguous(), positions, grid)
        out = torch.complex(grid[:n_classes], grid[n_classes : 2 * n_classes])
        return out, grid[2 * n_classes :]

    def to_real(self, fourier: torch.Tensor) -> torch.Tensor:
        """``(K, p, p)`` centred transforms to ``(K, b, b)`` real references."""
        p = self.padded_side
        x = torch.fft.ifft2(torch.fft.ifftshift(fourier, dim=(-2, -1))).real
        x = torch.fft.fftshift(x, dim=(-2, -1))
        x = x / linear_gridding_correction(p, 2, device=x.device)
        return _crop(x, self.box, 2)

    def grid_shells(self, device: torch.device | None = None) -> torch.Tensor:
        """Shells of the centred ``(p, p)`` grid, in image pixels."""
        return shell_index(
            self.grid_shape,
            image_side=self.box,
            rfft=False,
            fftshift=True,
            device=device,
        )


class CentralSlice3D:
    """Central slices of 3D references, via :mod:`torch_fourier_slice`.

    Prepared references and accumulators are rfft volumes
    ``(K, p, p, p // 2 + 1)`` with DC at the origin.

    Parameters
    ----------
    box : int
        Side of the particle images.
    pad : float
        Fourier oversampling of the references (2 by default).
    """

    ndim = 3

    def __init__(self, box: int, pad: float = 2.0) -> None:
        self.box = box
        self.padded_side = _padded_side(box, pad)

    @property
    def oversampling(self) -> float:
        """``(padded_side / box) ** 3``."""
        return float((self.padded_side / self.box) ** 3)

    @property
    def grid_shape(self) -> tuple[int, ...]:
        """``(p, p, p // 2 + 1)``."""
        p = self.padded_side
        return (p, p, p // 2 + 1)

    def prepare(self, references: torch.Tensor) -> torch.Tensor:
        """``(K, b, b, b)`` real to ``(K, p, p, p // 2 + 1)`` rfft volumes."""
        p = self.padded_side
        x = _pad(references, p, 3)
        x = x / linear_gridding_correction(p, 3, device=x.device)
        return rfft_centered(x, 3).contiguous()

    def project(
        self,
        prepared: torch.Tensor,
        rotations: torch.Tensor,
        fftfreq_max: float = 0.5,
    ) -> torch.Tensor:
        """``(R, K, b, b // 2 + 1)`` central slices."""
        # the rfft layer takes the passive (image -> volume) rotation
        return extract_central_slices_rfft_3d_multichannel(
            prepared,
            rotations.to(prepared.device).transpose(-1, -2).contiguous(),
            output_shape=(self.box, self.box),
            fftfreq_max=fftfreq_max,
        )

    def backproject(
        self,
        slices: torch.Tensor,
        weights: torch.Tensor,
        rotations: torch.Tensor,
        fftfreq_max: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Splat slices and weights into ``(K, p, p, p // 2 + 1)``."""
        p = self.padded_side
        data, weight = insert_central_slices_rfft_3d_multichannel(
            slices.to(torch.complex64).contiguous(),
            volume_shape=(p, p, p),
            rotation_matrices=rotations.to(slices.device)
            .transpose(-1, -2)
            .contiguous(),
            weights=weights.float().contiguous(),
            fftfreq_max=fftfreq_max,
        )
        return data, weight

    def to_real(self, fourier: torch.Tensor) -> torch.Tensor:
        """``(K, p, p, p // 2 + 1)`` to ``(K, b, b, b)`` real references."""
        p = self.padded_side
        x = irfft_centered(fourier, (p, p, p))
        x = x / linear_gridding_correction(p, 3, device=x.device)
        return _crop(x, self.box, 3)

    def grid_shells(self, device: torch.device | None = None) -> torch.Tensor:
        """Shells of the rfft grid, in image pixels."""
        p = self.padded_side
        return shell_index((p, p, p), image_side=self.box, rfft=True, device=device)
