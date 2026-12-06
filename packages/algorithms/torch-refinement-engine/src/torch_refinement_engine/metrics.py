"""Comparisons with a known ground truth, for validating on simulations.

Classes are found only up to a relabelling and references only up to a
rotation and a shift, so the comparisons first match labels
(:func:`match_classes`) or align images (:func:`align_2d`).
"""

from __future__ import annotations

import itertools

import torch

from .fourier import irfft_centered, rfft_centered
from .grids import inplane_rotations
from .mstep import fourier_shell_correlation
from .projectors import Rotate2D


def confusion_matrix(
    predicted: torch.Tensor, true: torch.Tensor, n_predicted: int, n_true: int
) -> torch.Tensor:
    """``(n_predicted, n_true)`` counts of each (predicted, true) label pair."""
    flat = predicted.long() * n_true + true.long()
    counts = torch.bincount(flat, minlength=n_predicted * n_true)
    return counts.reshape(n_predicted, n_true)


def match_classes(
    predicted: torch.Tensor, true: torch.Tensor, n_classes: int
) -> torch.Tensor:
    """``(n_classes,)`` the true label best matching each predicted label.

    The assignment maximising the number of agreeing particles: exhaustive
    over permutations for up to 8 classes, greedy on the confusion matrix
    beyond that.
    """
    counts = confusion_matrix(predicted, true, n_classes, n_classes).cpu()
    if n_classes <= 8:
        best, best_score = None, -1
        for perm in itertools.permutations(range(n_classes)):
            score = int(counts[torch.arange(n_classes), torch.tensor(perm)].sum())
            if score > best_score:
                best, best_score = perm, score
        return torch.tensor(best)
    mapping = torch.full((n_classes,), -1, dtype=torch.long)
    work = counts.clone().double()
    for _ in range(n_classes):
        i, j = divmod(int(work.argmax()), n_classes)
        mapping[i] = j
        work[i, :] = -1
        work[:, j] = -1
    return mapping


def class_assignment_accuracy(
    predicted: torch.Tensor, true: torch.Tensor, n_classes: int
) -> float:
    """Fraction of particles in the right class, after :func:`match_classes`."""
    mapping = match_classes(predicted, true, n_classes).to(predicted.device)
    return float((mapping[predicted] == true).float().mean())


def align_2d(
    images: torch.Tensor, reference: torch.Tensor, angular_step: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate and shift ``images`` onto ``reference`` (cross-correlation).

    An exhaustive in-plane search on an ``angular_step`` grid; at the best
    angle the shift is the FFT cross-correlation peak, refined to sub-pixel
    precision by a parabola through its neighbours and applied as a phase.

    Parameters
    ----------
    images : torch.Tensor
        ``(n, b, b)`` centred images.
    reference : torch.Tensor
        ``(b, b)`` centred reference.
    angular_step : float
        Rotation step (degrees).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        The ``(n, b, b)`` aligned images, the ``(n, 2, 2)`` rotations and
        the ``(n, 2)`` xy shifts (pixels) applied after them.
    """
    b = reference.shape[-1]
    n = images.shape[0]
    projector = Rotate2D(b)
    rotations = inplane_rotations(angular_step, device=images.device)
    slices = projector.project(projector.prepare(images), rotations)  # (R, n, b, w)
    ref = rfft_centered(reference, 2)
    cc = torch.fft.irfftn(slices * ref.conj(), s=(b, b))  # peaks at the displacement
    best_r = cc.flatten(-2).amax(-1).argmax(0)  # (n,)
    cc = cc[best_r, torch.arange(n)]  # (n, b, b)
    flat = cc.flatten(-2).argmax(-1)
    iy, ix = flat // b, flat % b
    rows = torch.arange(n)

    def _vertex(minus: torch.Tensor, centre: torch.Tensor, plus: torch.Tensor):
        """Sub-pixel offset of a parabola's vertex through three samples."""
        curvature = minus - 2 * centre + plus
        safe = torch.where(
            curvature.abs() > 1e-12, curvature, -torch.ones_like(curvature)
        )
        return (0.5 * (minus - plus) / safe).clamp(-0.5, 0.5)

    fy = _vertex(
        cc[rows, (iy - 1) % b, ix], cc[rows, iy, ix], cc[rows, (iy + 1) % b, ix]
    )
    fx = _vertex(
        cc[rows, iy, (ix - 1) % b], cc[rows, iy, ix], cc[rows, iy, (ix + 1) % b]
    )
    displacement = torch.stack([ix.float() + fx, iy.float() + fy], -1)
    displacement = torch.where(displacement > b / 2, displacement - b, displacement)
    shifts = -displacement  # (n, 2) xy, applied after the rotation
    ky = torch.fft.fftfreq(b, device=images.device)[:, None]
    kx = torch.fft.rfftfreq(b, device=images.device)[None, :]
    phase = kx * shifts[:, 0, None, None] + ky * shifts[:, 1, None, None]
    shifted = slices[best_r, rows] * torch.exp(-2j * torch.pi * phase)
    return irfft_centered(shifted, (b, b)), rotations[best_r], shifts


def aligned_frc(
    images: torch.Tensor, reference: torch.Tensor, angular_step: float = 1.0
) -> torch.Tensor:
    """``(n, n_shells)`` FRC of each image with ``reference`` after alignment."""
    aligned, _, _ = align_2d(images, reference, angular_step)
    return torch.stack([fourier_shell_correlation(a, reference, 2) for a in aligned])
