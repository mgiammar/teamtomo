import pytest
import torch

from torch_refinement_engine.fourier import (
    irfft_centered,
    rfft_centered,
    rfft_multiplicity,
)
from torch_refinement_engine.projectors import CentralSlice3D, Rotate2D
from torch_refinement_engine.simulate import GaussianBlobs, random_rotations


def _rotations(n, ndim, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    return random_rotations(n, ndim, generator=g).to(device)


def _full_inner(projector, a, b):
    """Re <a, b> over the full transform of an accumulator grid."""
    if projector.ndim == 2:  # a full (not rfft) grid
        return (a.conj() * b).real.sum()
    p = projector.padded_side
    m = rfft_multiplicity((p, p, p), device=a.device)
    return (m * (a.conj() * b).real).sum()


@pytest.mark.parametrize("box", [32, 33])
@pytest.mark.parametrize("ndim", [2, 3])
def test_forward_matches_the_analytic_images(device, box, ndim):
    """Slices are the DFTs of the rotated (projected) references."""
    blobs = GaussianBlobs.random(10, ndim, radius=7, seed=1)
    projector = Rotate2D(box) if ndim == 2 else CentralSlice3D(box)
    rotations = _rotations(6, ndim, device)
    prepared = projector.prepare(blobs.render(box, device=device)[None])
    images = irfft_centered(projector.project(prepared, rotations)[:, 0], (box, box))
    expected = blobs.images(rotations, torch.zeros(6, 2, device=device), box)
    # linear interpolation of a twofold-padded transform
    assert (images - expected).norm() / expected.norm() < 0.03


@pytest.mark.parametrize("box", [32, 33])
@pytest.mark.parametrize("ndim", [2, 3])
def test_backproject_is_the_adjoint(device, box, ndim):
    """<y, A x> over the slices equals <A^T y, x> over the accumulator."""
    projector = Rotate2D(box) if ndim == 2 else CentralSlice3D(box)
    rotations = _rotations(5, ndim, device, seed=3)
    g = torch.Generator().manual_seed(4)
    x = projector.prepare(torch.randn(2, *(box,) * ndim, generator=g).to(device))
    # Hermitian-consistent slices, as the transforms of real images are
    y = rfft_centered(torch.randn(5, 2, box, box, generator=g).to(device), 2)
    m = rfft_multiplicity((box, box), device=device)
    lhs = (m * (y.conj() * projector.project(x, rotations)).real).sum()
    data, _ = projector.backproject(y, torch.ones(y.shape, device=device), rotations)
    rhs = _full_inner(projector, data, x)
    torch.testing.assert_close(lhs, rhs, rtol=1e-4, atol=0)


@pytest.mark.parametrize("ndim", [2, 3])
def test_reconstruction_from_analytic_projections(device, ndim):
    """data / weight from many noiseless views recovers the reference."""
    box = 32
    blobs = GaussianBlobs.random(10, ndim, radius=7, seed=5)
    projector = Rotate2D(box) if ndim == 2 else CentralSlice3D(box)
    n = 90 if ndim == 2 else 3000
    rotations = _rotations(n, ndim, device, seed=6)
    images = blobs.images(rotations, torch.zeros(n, 2, device=device), box)
    slices = rfft_centered(images, 2)[:, None]
    data, weight = projector.backproject(
        slices, torch.ones(slices.shape, device=device), rotations
    )
    assert data.shape == (1, *projector.grid_shape)
    assert weight.shape == (1, *projector.grid_shape)
    filled = weight > 1e-3 * weight.max()
    ratio = torch.where(filled, data / weight.clamp(min=1e-12), 0)
    recon = projector.to_real(ratio)[0]
    truth = blobs.render(box, device=device)
    # the diagonal (data / weight) normalisation of box-sized slices splatted
    # into a twofold-padded grid leaves the shells between slice samples
    # partly filled; this pins today's accuracy (2D 12.7%, 3D 7.3%), which an
    # exact (iterative) regularised solve should improve on
    limit = 0.14 if ndim == 2 else 0.08
    assert (recon - truth).norm() / truth.norm() < limit


@pytest.mark.parametrize("ndim", [2, 3])
def test_fftfreq_max_zeroes_high_frequencies(ndim):
    box = 32
    projector = Rotate2D(box) if ndim == 2 else CentralSlice3D(box)
    prepared = projector.prepare(torch.randn(1, *(box,) * ndim))
    slices = projector.project(prepared, _rotations(3, ndim, "cpu"), fftfreq_max=0.25)
    assert slices[:, :, 0, 9:].abs().max() == 0  # x frequencies past 8 / 32
    assert slices[:, :, 0, 1:8].abs().min() > 0


def test_grid_shells_count_image_pixels():
    r2, r3 = Rotate2D(16), CentralSlice3D(16)
    s2, s3 = r2.grid_shells(), r3.grid_shells()
    assert s2.shape == (32, 32)
    assert s2[16, 16] == 0  # DC at the centre of the full grid
    assert s2[16, 16 + 14] == 7  # padded x offset 14 is image frequency 7
    assert s3.shape == (32, 32, 17)
    assert s3[0, 0, 16] == 8
    assert (r2.oversampling, r3.oversampling) == (4.0, 8.0)
