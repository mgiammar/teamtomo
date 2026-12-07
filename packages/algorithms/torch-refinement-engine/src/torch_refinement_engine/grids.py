"""Pose grids: rotations (SO(2) or SO(3)) and in-plane translations.

Every rotation is an *active* rotation matrix (``xy`` or ``xyz``), the
convention of :mod:`torch_refinement_engine.simulate`. Translations are ``xy``
pixel offsets, applied after the rotation.

Global searches score every particle against one shared set of rotations;
translations are offsets from each particle's current shift. Local grids are
small sets of rotations near the identity, composed with a particle's current
rotation (``R_current @ offset``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch_affine_utils.transforms_3d import Ry, Rz
from torch_so3 import get_local_high_resolution_angles, get_uniform_euler_angles

from .simulate import rotation_matrices_2d


def euler_zyz_to_matrix(angles: torch.Tensor) -> torch.Tensor:
    """``(..., 3)`` intrinsic ZYZ Euler angles (degrees) to ``(..., 3, 3)``.

    ``R = Rz(phi) @ Ry(theta) @ Rz(psi)`` acting on ``xyz`` column vectors,
    with ``angles[..., 0:3] = (phi, theta, psi)`` as :mod:`torch_so3` returns
    them.
    """
    phi, theta, psi = angles.float().unbind(-1)
    r = Rz(phi)[..., :3, :3] @ Ry(theta)[..., :3, :3] @ Rz(psi)[..., :3, :3]
    return r.to(angles.device)


def inplane_rotations(
    step: float,
    max_angle: float = 180.0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``(R, 2, 2)`` in-plane rotations every ``step`` degrees.

    The full circle by default; ``max_angle < 180`` gives the local set
    ``[-max_angle, max_angle]``, which always contains the identity.
    """
    if max_angle >= 180.0:
        n = max(1, round(360.0 / step))
        angles = torch.arange(n, dtype=torch.float32) * (360.0 / n)
    else:
        n = math.floor(max_angle / step + 1e-6)
        angles = torch.arange(-n, n + 1, dtype=torch.float32) * step
    return rotation_matrices_2d(angles).to(device)


def so3_rotations(
    step: float,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``(R, 3, 3)`` rotations covering SO(3) about every ``step`` degrees.

    A Hopf-fibration grid from :func:`torch_so3.get_uniform_euler_angles`:
    near-uniform view directions ``step`` apart on the sphere, each with
    in-plane rotations ``step`` apart.
    """
    angles = get_uniform_euler_angles(
        psi_step=step, theta_step=step, base_grid_method="uniform"
    )
    return euler_zyz_to_matrix(angles).to(device)


def local_so3_offsets(
    step: float,
    max_angle: float,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``(L, 3, 3)`` rotations near the identity, to compose with a pose.

    A cap of tilts up to ``max_angle`` degrees with in-plane rotations in
    ``[-max_angle, max_angle]``, all ``step`` apart, from
    :func:`torch_so3.get_local_high_resolution_angles`. Contains the
    identity.
    """
    angles = get_local_high_resolution_angles(
        coarse_phi_step=max_angle,
        coarse_theta_step=max_angle,
        coarse_psi_step=max_angle,
        fine_phi_step=step,
        fine_theta_step=step,
        fine_psi_step=step,
        base_grid_method="uniform",
    )
    return euler_zyz_to_matrix(angles).to(device)


def translation_grid(
    max_shift: float,
    step: float,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``(T, 2)`` ``xy`` offsets on a square lattice within a disc.

    The lattice has spacing ``step`` pixels and keeps the points within
    ``max_shift`` of the origin, which is always included.
    """
    n = math.floor(max_shift / step + 1e-6)
    axis = torch.arange(-n, n + 1, dtype=torch.float32) * step
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    keep = xy.norm(dim=-1) <= max_shift + 1e-6
    return xy[keep].to(device)


def angular_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle in degrees of the rotation taking ``b`` to ``a`` (broadcasts)."""
    rel = a @ b.transpose(-1, -2)
    if a.shape[-1] == 2:
        return torch.rad2deg(torch.atan2(rel[..., 1, 0], rel[..., 0, 0]).abs())
    trace = rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(torch.arccos(((trace - 1) / 2).clamp(-1.0, 1.0)))


@dataclass
class PoseGrid:
    """The poses one expectation step scores.

    Attributes
    ----------
    rotations : torch.Tensor
        ``(R, ndim, ndim)`` rotations shared by every particle.
    shifts : torch.Tensor
        ``(T, 2)`` ``xy`` offsets from each particle's current shift.
    """

    rotations: torch.Tensor
    shifts: torch.Tensor

    @property
    def n_rotations(self) -> int:
        """Number of rotations."""
        return int(self.rotations.shape[0])

    @property
    def n_shifts(self) -> int:
        """Number of translation offsets."""
        return int(self.shifts.shape[0])

    @classmethod
    def global_2d(
        cls,
        angular_step: float,
        max_shift: float,
        shift_step: float,
        device: torch.device | str | None = None,
    ) -> PoseGrid:
        """Every in-plane rotation, translations within ``max_shift``."""
        return cls(
            inplane_rotations(angular_step, device=device),
            translation_grid(max_shift, shift_step, device=device),
        )

    @classmethod
    def global_3d(
        cls,
        angular_step: float,
        max_shift: float,
        shift_step: float,
        device: torch.device | str | None = None,
    ) -> PoseGrid:
        """A uniform SO(3) grid, translations within ``max_shift``."""
        return cls(
            so3_rotations(angular_step, device=device),
            translation_grid(max_shift, shift_step, device=device),
        )


@dataclass
class AdaptiveGrid:
    """A coarse grid and its twice-finer children, for adaptive searches.

    RELION's adaptive oversampling (``--oversampling 1``): every particle
    is scored on the coarse grid at a coarse resolution, and only the
    children of its significant coarse poses on the fine grid at full
    resolution. Each coarse rotation has two fine children half a step
    apart, each coarse shift the four fine shifts of a 2x2 block.

    Attributes
    ----------
    coarse : PoseGrid
        The coarse rotations and shifts, at the centres of their children.
    fine : PoseGrid
        The fine rotations and shifts.
    rotation_parent : torch.Tensor
        ``(R_fine,)`` coarse rotation of each fine rotation.
    shift_parent : torch.Tensor
        ``(T_fine,)`` coarse shift of each fine shift.
    """

    coarse: PoseGrid
    fine: PoseGrid
    rotation_parent: torch.Tensor
    shift_parent: torch.Tensor

    @property
    def rotation_children(self) -> torch.Tensor:
        """``(R_coarse, 2)`` fine children of each coarse rotation."""
        n = self.coarse.n_rotations
        return torch.arange(2 * n, device=self.rotation_parent.device).reshape(n, 2)

    @classmethod
    def inplane(
        cls,
        angular_step: float,
        max_shift: float,
        shift_step: float,
        device: torch.device | str | None = None,
    ) -> AdaptiveGrid:
        """Fine in-plane poses at half the given steps, with coarse parents.

        Rotations every ``angular_step / 2`` degrees and shifts every
        ``shift_step / 2`` pixels within ``max_shift``.
        """
        n_coarse = max(1, round(360.0 / angular_step))
        step = 360.0 / n_coarse
        fine_angles = torch.arange(2 * n_coarse, dtype=torch.float32) * (step / 2)
        coarse_angles = torch.arange(n_coarse, dtype=torch.float32) * step + step / 4
        h = shift_step / 2
        fine_shifts = translation_grid(max_shift, h)
        lattice = torch.round(fine_shifts / h).long()  # integer fine coordinates
        block = torch.div(lattice, 2, rounding_mode="floor")  # 2x2 blocks
        blocks, shift_parent = torch.unique(block, dim=0, return_inverse=True)
        coarse_shifts = (2 * blocks.float() + 0.5) * h
        return cls(
            coarse=PoseGrid(
                rotation_matrices_2d(coarse_angles).to(device), coarse_shifts.to(device)
            ),
            fine=PoseGrid(
                rotation_matrices_2d(fine_angles).to(device), fine_shifts.to(device)
            ),
            rotation_parent=torch.arange(2 * n_coarse, device=device) // 2,
            shift_parent=shift_parent.to(device),
        )
