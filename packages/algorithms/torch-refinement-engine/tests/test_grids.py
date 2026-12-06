import torch

from torch_refinement_engine.grids import (
    PoseGrid,
    angular_distance,
    euler_zyz_to_matrix,
    inplane_rotations,
    local_so3_offsets,
    so3_rotations,
    translation_grid,
)
from torch_refinement_engine.simulate import random_rotations, rotation_matrices_2d


def test_euler_zyz():
    torch.testing.assert_close(euler_zyz_to_matrix(torch.zeros(3)), torch.eye(3))
    # a pure Rz(90) takes x to y
    r = euler_zyz_to_matrix(torch.tensor([90.0, 0.0, 0.0]))
    torch.testing.assert_close(r @ torch.tensor([1.0, 0, 0]), torch.tensor([0.0, 1, 0]))


def test_inplane_rotations():
    full = inplane_rotations(10.0)
    assert full.shape == (36, 2, 2)
    torch.testing.assert_close(full[0], torch.eye(2))
    local = inplane_rotations(1.0, max_angle=3.0)
    assert local.shape == (7, 2, 2)
    assert angular_distance(local, torch.eye(2)).max() <= 3.0 + 1e-4


def test_angular_distance():
    a = rotation_matrices_2d(torch.tensor([30.0, -100.0]))
    torch.testing.assert_close(
        angular_distance(a, torch.eye(2)), torch.tensor([30.0, 100.0])
    )
    r = euler_zyz_to_matrix(torch.tensor([0.0, 25.0, 0.0]))
    torch.testing.assert_close(angular_distance(r, torch.eye(3)), torch.tensor(25.0))


def test_so3_grid_covers_so3():
    """Every rotation is within about 0.8 steps of a grid rotation."""
    step = 15.0
    grid = so3_rotations(step)
    eye = torch.eye(3).expand_as(grid)
    torch.testing.assert_close(grid @ grid.transpose(-1, -2), eye, rtol=0, atol=1e-5)
    queries = random_rotations(2000, 3, generator=torch.Generator().manual_seed(0))
    nearest = angular_distance(queries[:, None], grid[None]).min(dim=1).values
    assert nearest.max() < 0.8 * step


def test_local_so3_offsets_cover_a_neighbourhood():
    step, extent = 2.0, 6.0
    offsets = local_so3_offsets(step, extent)
    distance = angular_distance(offsets, torch.eye(3))
    assert distance.min() == 0  # the identity is included
    assert distance.max() < 1.5 * extent
    # small random rotations (within 4 degrees) are within a step of an offset
    g = torch.Generator().manual_seed(1)
    axis = torch.randn(500, 3, generator=g)
    axis = axis / axis.norm(dim=-1, keepdim=True)
    angle = torch.deg2rad(4.0 * torch.rand(500, generator=g))
    k = torch.zeros(500, 3, 3)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k = k - k.transpose(-1, -2)
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    small = torch.eye(3) + s * k + (1 - c) * (k @ k)  # Rodrigues
    nearest = angular_distance(small[:, None], offsets[None]).min(dim=1).values
    assert nearest.max() < step


def test_translation_grid():
    t = translation_grid(3.0, 1.0)
    assert t.shape == (29, 2)
    assert t.norm(dim=-1).max() <= 3.0
    assert (t.norm(dim=-1) == 0).sum() == 1


def test_pose_grid():
    g2 = PoseGrid.global_2d(angular_step=10.0, max_shift=2.0, shift_step=1.0)
    assert (g2.n_rotations, g2.n_shifts) == (36, 13)
    g3 = PoseGrid.global_3d(angular_step=30.0, max_shift=0.0, shift_step=1.0)
    assert g3.rotations.shape[1:] == (3, 3)
    assert g3.n_shifts == 1
