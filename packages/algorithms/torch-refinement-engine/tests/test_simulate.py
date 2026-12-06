import math

import pytest
import torch
from torch_fourier_slice import project_3d_to_2d

from torch_refinement_engine.data import ParticleStack
from torch_refinement_engine.simulate import (
    GaussianBlobs,
    ctf_images,
    random_rotations,
    rotation_matrices_2d,
    simulate_particles,
)


def test_3d_projection_matches_torch_fourier_slice():
    """The analytic projection uses project_3d_to_2d's active convention."""
    box = 32
    blobs = GaussianBlobs.random(12, ndim=3, radius=7, sigma_range=(1.8, 2.5), seed=1)
    rotations = random_rotations(5, 3, generator=torch.Generator().manual_seed(2))
    analytic = blobs.images(rotations, torch.zeros(5, 2), box)
    numeric = project_3d_to_2d(blobs.render(box), rotations, interpolation="cubic")
    err = (analytic - numeric).norm() / analytic.norm()
    assert err < 5e-3
    # the transposed (passive) rotations are far off, so the convention is pinned
    passive = project_3d_to_2d(blobs.render(box), rotations.transpose(-1, -2))
    assert (analytic - passive).norm() / analytic.norm() > 0.2


def test_3d_identity_projection_is_the_z_sum():
    box = 32
    blobs = GaussianBlobs.random(8, ndim=3, radius=8, sigma_range=(1.8, 2.5), seed=3)
    image = blobs.images(torch.eye(3)[None], torch.zeros(1, 2), box)[0]
    torch.testing.assert_close(image, blobs.render(box).sum(dim=0), rtol=0, atol=1e-4)


def test_2d_rotation_direction():
    """A -90 degree rotation (clockwise) is torch.rot90 with k=1 (odd box)."""
    box = 33
    blobs = GaussianBlobs.random(6, ndim=2, radius=9, seed=4)
    rotated = blobs.images(
        rotation_matrices_2d(torch.tensor([-90.0])), torch.zeros(1, 2), box
    )
    expected = torch.rot90(blobs.render(box), k=1, dims=(-2, -1))
    torch.testing.assert_close(rotated[0], expected, rtol=0, atol=1e-5)


def test_shift_direction():
    """A shift of (dx, dy) moves the content by dx columns and dy rows."""
    box = 32
    blobs = GaussianBlobs.random(6, ndim=2, radius=6, seed=5)
    eye = torch.eye(2)[None]
    shifted = blobs.images(eye, torch.tensor([[2.0, -1.0]]), box)[0]
    expected = torch.roll(blobs.images(eye, torch.zeros(1, 2), box)[0], (-1, 2), (0, 1))
    # roll wraps the blobs' far tails round the box edge
    torch.testing.assert_close(shifted, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("ndim", [2, 3])
def test_random_rotations_are_rotations(ndim):
    r = random_rotations(1000, ndim, generator=torch.Generator().manual_seed(0))
    eye = torch.eye(ndim).expand_as(r)
    torch.testing.assert_close(r @ r.transpose(-1, -2), eye, rtol=0, atol=1e-5)
    torch.testing.assert_close(torch.linalg.det(r), torch.ones(1000), rtol=0, atol=1e-5)
    # uniform rotations average to zero
    assert r.mean(dim=0).abs().max() < 0.1


def test_ctf_layout():
    ctf = ctf_images(torch.tensor([1.0, 1.5]), pixel_size=2.0, box=32)
    assert ctf.shape == (2, 32, 17)
    # at DC only the amplitude contrast survives
    torch.testing.assert_close(ctf[:, 0, 0].abs(), torch.full((2,), 0.07))


@pytest.mark.parametrize("ndim", [2, 3])
def test_simulate_particles(ndim):
    objects = [GaussianBlobs.random(8, ndim, radius=8, seed=s) for s in range(3)]
    particles, truth = simulate_particles(
        objects, n_particles=600, box=32, snr=0.2, max_shift=3.0, seed=7
    )
    assert isinstance(particles, ParticleStack)
    assert particles.images.shape == (600, 32, 32)
    assert particles.ctfs.shape == (600, 32, 17)
    assert particles.n_optics_groups == 1
    assert truth.references.shape == (3, *(32,) * ndim)
    assert truth.rotations.shape == (600, ndim, ndim)
    assert truth.shifts.norm(dim=-1).max() <= 3.0
    counts = torch.bincount(truth.classes, minlength=3)
    assert counts.min() > 150
    noise = particles.images - truth.clean_images
    assert math.isclose(noise.var().item(), truth.noise_variance, rel_tol=0.02)
    snr = truth.clean_images.var(dim=(-2, -1)).mean() / noise.var()
    assert math.isclose(snr.item(), 0.2, rel_tol=0.02)


def test_simulation_is_reproducible():
    objects = [GaussianBlobs.random(5, 2, radius=6, seed=0)]
    a, _ = simulate_particles(objects, 10, 24, seed=3)
    b, _ = simulate_particles(objects, 10, 24, seed=3)
    torch.testing.assert_close(a.images, b.images)
