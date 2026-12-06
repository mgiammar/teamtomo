"""Fourier-space conventions shared by every part of the engine.

Layout
------
Images and volumes are real, square / cubic and centred on pixel ``n // 2``.
Their transforms are ``rfftn`` of the ``ifftshift``-ed array, so the DC
component sits at the array origin (the layout ``torch.fft.rfftn`` returns and
:mod:`torch_fourier_slice` uses). :func:`rfft_centered` and
:func:`irfft_centered` convert.

Noise and likelihood
--------------------
For a real image the rfft holds each Hermitian pair ``{k, -k}`` once, except
the ``kx = 0`` column (and the Nyquist column of an even side), which holds
both members. :func:`rfft_multiplicity` is 2 on the pixels that stand for a
pair and 1 on the self-paired columns, so ``sum(m * f)`` over the rfft equals
the sum of ``f`` over the full transform for any Hermitian-symmetric ``f``.

The noise power ``sigma2(k)`` is ``E|N(k)|^2`` (full complex power) of the
unnormalised DFT, and the log-likelihood of an image ``X`` given a model ``M``
is ``-sum_full |X - M|^2 / (2 sigma2)``, which for white real-space noise of
variance ``s^2`` per pixel (``sigma2 = n_pixels * s^2``) is exactly the
real-space Gaussian log-likelihood (Parseval).

Shells
------
Radial profiles (noise power, prior power, FSC) are indexed by integer shells
``round(|k| * n)`` with ``|k|`` in cycles per *image* pixel and ``n`` the
image side, so shell ``s`` is at ``s / n`` cycles/pixel and Nyquist is shell
``n // 2``. Corners beyond Nyquist fall in shell ``n // 2 + 1``, which callers
ignore.
"""

from __future__ import annotations

import torch
from torch_grid_utils import fftfreq_grid


def rfft_centered(x: torch.Tensor, ndim: int) -> torch.Tensor:
    """``rfftn`` over the last ``ndim`` dims of a centred real array."""
    dims = tuple(range(-ndim, 0))
    return torch.fft.rfftn(torch.fft.ifftshift(x, dim=dims), dim=dims)


def irfft_centered(x: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Inverse of :func:`rfft_centered` for a real array of spatial ``shape``."""
    ndim = len(shape)
    dims = tuple(range(-ndim, 0))
    return torch.fft.fftshift(torch.fft.irfftn(x, s=shape, dim=dims), dim=dims)


def rfft_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Shape of the rfft of a real array of spatial ``shape``."""
    return (*shape[:-1], shape[-1] // 2 + 1)


def rfft_multiplicity(
    shape: tuple[int, ...], device: torch.device | None = None
) -> torch.Tensor:
    """Hermitian multiplicity (2 or 1) of each pixel of an rfft of ``shape``."""
    m = torch.full(rfft_shape(shape), 2.0, device=device)
    m[..., 0] = 1.0
    if shape[-1] % 2 == 0:
        m[..., -1] = 1.0
    return m


def frequency_radius(
    shape: tuple[int, ...],
    rfft: bool = True,
    fftshift: bool = False,
    device: torch.device | None = None,
) -> torch.Tensor:
    """``|k|`` in cycles per pixel of a grid of spatial ``shape``."""
    return fftfreq_grid(
        image_shape=shape,  # type: ignore[arg-type]
        rfft=rfft,
        fftshift=fftshift,
        norm=True,
        device=device,
    )


def shell_index(
    shape: tuple[int, ...],
    image_side: int | None = None,
    rfft: bool = True,
    fftshift: bool = False,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Integer shell of each pixel of a Fourier grid of spatial ``shape``.

    Parameters
    ----------
    shape : tuple[int, ...]
        Real-space shape of the grid (2D or 3D).
    image_side : int | None
        Side of the *images* the shells are counted in. A reference padded to
        ``p`` times the image side has its shells at ``|k| * image_side``, so
        a padded grid and the image share one shell numbering. Defaults to the
        grid's own side.
    rfft : bool
        Whether the grid is an rfft (half) grid.
    fftshift : bool
        Whether the grid is fftshifted (DC at the centre).
    device : torch.device | None
        Device of the output.

    Returns
    -------
    torch.Tensor
        Long tensor of shells, ``image_side // 2 + 1`` past Nyquist.
    """
    n = shape[-1] if image_side is None else image_side
    radius = frequency_radius(shape, rfft=rfft, fftshift=fftshift, device=device)
    shells = torch.round(radius * n).long()
    return shells.clamp(max=n // 2 + 1)


def n_shells(image_side: int) -> int:
    """Number of shells up to and including Nyquist."""
    return image_side // 2 + 1


def shell_sum(x: torch.Tensor, shells: torch.Tensor, image_side: int) -> torch.Tensor:
    """Sum ``x`` over each shell, ``(..., *grid) -> (..., n_shells)``.

    The beyond-Nyquist bin is dropped.
    """
    batch = x.shape[: x.ndim - shells.ndim]
    flat = x.reshape(*batch, -1)
    index = shells.reshape(-1).expand(*batch, -1)
    out = flat.new_zeros((*batch, image_side // 2 + 2))
    out.scatter_add_(-1, index, flat)
    return out[..., : n_shells(image_side)]


def shell_mean(
    x: torch.Tensor,
    shells: torch.Tensor,
    image_side: int,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted mean of ``x`` over each shell (empty shells give 0)."""
    w = torch.ones_like(shells, dtype=x.dtype) if weights is None else weights
    total = shell_sum(x * w, shells, image_side)
    norm = shell_sum(w.expand_as(x), shells, image_side)
    return total / norm.clamp(min=torch.finfo(x.dtype).tiny)


def expand_shells(profile: torch.Tensor, shells: torch.Tensor) -> torch.Tensor:
    """Spread a radial profile ``(..., n_shells)`` onto a grid of shells.

    Pixels past Nyquist take the Nyquist value.
    """
    index = shells.clamp(max=profile.shape[-1] - 1)
    return profile[..., index]


def frequency_mask(
    shape: tuple[int, ...],
    fftfreq_max: float,
    rfft: bool = True,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Boolean mask of the Fourier pixels at or below ``fftfreq_max``."""
    radius = frequency_radius(shape, rfft=rfft, device=device)
    return radius <= fftfreq_max + 1e-6


def linear_gridding_correction(
    side: int, ndim: int, device: torch.device | None = None
) -> torch.Tensor:
    """Real-space apodisation of (bi/tri)linear Fourier interpolation.

    ``sinc^2`` per axis on a centred grid: sampling (or splatting into) a
    Fourier grid with the tent kernel multiplies the real-space content by
    this, so divide by it before a projection or after a reconstruction.
    Matches :mod:`torch_fourier_slice`'s correction for ``"linear"``.
    """
    v = torch.fft.fftshift(torch.fft.fftfreq(side, device=device))
    k = torch.sinc(v) ** 2
    out = k
    for _ in range(ndim - 1):
        out = out[..., None] * k
    return out
