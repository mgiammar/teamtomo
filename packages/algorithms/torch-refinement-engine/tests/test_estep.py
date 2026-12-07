import math

import pytest
import torch

from torch_refinement_engine.data import ParticleStack
from torch_refinement_engine.estep import (
    data_log_likelihood_constant,
    gaussian_score,
    posterior,
    prepare_batch,
)
from torch_refinement_engine.fourier import (
    n_shells,
    rfft_centered,
)
from torch_refinement_engine.grids import (
    inplane_rotations,
    so3_rotations,
    translation_grid,
)
from torch_refinement_engine.noise import initial_noise_power
from torch_refinement_engine.projectors import CentralSlice3D, Rotate2D
from torch_refinement_engine.simulate import (
    GaussianBlobs,
    ctf_images,
    simulate_particles,
)
from torch_refinement_engine.state import ParticleState


def _flat_noise(box, value, device):
    return torch.full((1, n_shells(box)), value, device=device)


def test_score_matches_the_direct_residual(device):
    """gaussian_score + constant is -1/2 sum_full |X - C S P|^2 / sigma2."""
    box, n, n_classes, n_rot = 24, 3, 2, 4
    g = torch.Generator().manual_seed(0)
    images = torch.randn(n, box, box, generator=g).to(device)
    ctfs = ctf_images(torch.tensor([1.0, 1.4, 2.0]), 1.5, box).to(device)
    particles = ParticleStack(images, ctfs, pixel_size=1.5)
    state = ParticleState.initial(n, 2, device=device)
    state.offsets = torch.tensor([[0.5, -1.0], [0.0, 0.0], [2.0, 1.5]], device=device)
    shells = torch.arange(n_shells(box), dtype=torch.float32, device=device)
    noise = (1000.0 + 50 * shells)[None]
    batch = prepare_batch(particles, torch.arange(n), state, noise, fftfreq_max=0.4)
    full_slices = rfft_centered(
        torch.randn(n_classes, n_rot, box, box, generator=g).to(device), 2
    )
    shifts = translation_grid(1.0, 1.0, device=device)
    ll = gaussian_score(batch, batch.take(full_slices), shifts)
    ll = ll + data_log_likelihood_constant(batch)[:, None, None, None]

    # direct: over the kept pixels but DC, with the Hermitian multiplicity
    x, c = batch.images, batch.ctfs
    p = batch.take(full_slices)  # (K, R, F)
    total = state.offsets[:, None] + shifts[None]  # (n, T, 2)
    ramp = torch.exp(-2j * math.pi * (total @ batch.frequencies.T))  # S_s
    model = c[:, None, None, None] * ramp[:, :, None, None] * p[None, None]
    resid = (x[:, None, None, None] - model).abs() ** 2
    expected = -0.5 * (
        batch.score_multiplicity * resid * batch.inv_noise[:, None, None, None]
    ).sum(-1)
    torch.testing.assert_close(ll, expected, rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("ndim", [2, 3])
def test_score_peaks_at_the_true_pose(device, ndim):
    """Particles simulated at on-grid poses are scored best at those poses."""
    box = 32
    objects = [GaussianBlobs.random(10, ndim, radius=8, seed=s) for s in range(2)]
    projector = Rotate2D(box) if ndim == 2 else CentralSlice3D(box)
    rotations = (inplane_rotations(15.0) if ndim == 2 else so3_rotations(30.0)).to(
        device
    )
    shifts = translation_grid(2.0, 1.0, device=device)
    g = torch.Generator().manual_seed(1)
    n = 24
    true_class = torch.randint(0, 2, (n,), generator=g)
    true_rot = torch.randint(0, rotations.shape[0], (n,), generator=g)
    true_shift = torch.randint(0, shifts.shape[0], (n,), generator=g)
    images = torch.stack(
        [
            objects[int(k)].images(rotations[r][None], shifts[t][None], box)[0]
            for k, r, t in zip(true_class, true_rot, true_shift, strict=True)
        ]
    ).to(device)
    ctfs = ctf_images(torch.linspace(0.8, 2.0, n), 2.0, box).to(device)
    clean = torch.fft.irfftn(
        torch.fft.rfftn(torch.fft.ifftshift(images, dim=(-2, -1)), dim=(-2, -1)) * ctfs,
        s=(box, box),
    )
    clean = torch.fft.fftshift(clean, dim=(-2, -1))
    noisy = clean + 0.05 * clean.std() * torch.randn(n, box, box, generator=g).to(
        device
    )
    particles = ParticleStack(noisy, ctfs, pixel_size=2.0)
    state = ParticleState.initial(n, ndim, device=device)
    noise = _flat_noise(box, box * box * (0.05 * clean.std()) ** 2, device)
    batch = prepare_batch(particles, torch.arange(n), state, noise, fftfreq_max=0.4)
    refs = torch.stack([o.render(box, device=device) for o in objects])
    slices = projector.project(projector.prepare(refs), rotations)  # (R, K, b, w)
    ll = gaussian_score(batch, batch.take(slices.transpose(0, 1)), shifts)
    post = posterior(
        ll, batch, shifts, torch.ones(2, device=device) / 2, offset_sigma=100.0
    )
    best = post.best.cpu()
    assert (best[:, 0] == true_shift).all()
    assert (best[:, 1] == true_class).all()
    assert (best[:, 2] == true_rot).all()
    assert post.max_posterior.min() > 0.99


def test_posterior_normalisation_temperature_and_pruning():
    torch.manual_seed(0)
    n, t, k, r = 4, 3, 2, 5
    ll = 3 * torch.randn(n, t, k, r)

    class _B:
        offsets = torch.zeros(n, 2)

    shifts = torch.zeros(t, 2)
    flat = posterior(ll, _B, shifts, torch.ones(k) / k, offset_sigma=1e6)
    torch.testing.assert_close(flat.weights.sum(dim=(1, 2, 3)), torch.ones(n))
    torch.testing.assert_close(
        flat.weights, torch.softmax(ll.reshape(n, -1), -1).reshape(ll.shape)
    )
    hard = posterior(ll, _B, shifts, torch.ones(k) / k, offset_sigma=1e6, beta=1e4)
    assert torch.allclose(hard.max_posterior, torch.ones(n))
    pruned = posterior(
        ll, _B, shifts, torch.ones(k) / k, offset_sigma=1e6, keep_mass=0.5
    )
    torch.testing.assert_close(pruned.weights.sum(dim=(1, 2, 3)), torch.ones(n))
    assert (pruned.n_significant < t * k * r).all()
    assert (pruned.n_significant >= 1).all()
    # the class prior moves mass towards the favoured class
    favoured = posterior(ll, _B, shifts, torch.tensor([0.9, 0.1]), offset_sigma=1e6)
    assert (favoured.weights[:, :, 0].sum() > flat.weights[:, :, 0].sum()).item()


def test_offset_prior_is_on_the_absolute_shift():
    n = 1
    ll = torch.zeros(n, 3, 1, 1)

    class _B:
        offsets = torch.tensor([[1.0, 0.0]])

    shifts = torch.tensor([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    post = posterior(ll, _B, shifts, torch.ones(1), offset_sigma=1.0)
    w = post.weights[0, :, 0, 0]
    # absolute shifts 0, 1, 2: weights proportional to exp(-s^2 / 2)
    expected = torch.exp(-torch.tensor([0.0, 1.0, 4.0]) / 2)
    torch.testing.assert_close(w, expected / expected.sum())


def test_initial_noise_power_of_pure_noise(device):
    box, s = 32, 0.5
    g = torch.Generator().manual_seed(0)
    images = s * torch.randn(3000, box, box, generator=g).to(device)
    ctfs = torch.ones(3000, box, box // 2 + 1, device=device)
    power = initial_noise_power(ParticleStack(images, ctfs, pixel_size=1.0))
    assert power.shape == (1, n_shells(box))
    expected = box * box * s**2
    torch.testing.assert_close(
        power[0, 1:], torch.full_like(power[0, 1:], expected), rtol=0.05, atol=0
    )


def test_initial_noise_power_of_simulated_particles(device):
    """At low SNR the estimate is close to the injected white noise."""
    objects = [GaussianBlobs.random(10, 2, radius=8, seed=0)]
    particles, truth = simulate_particles(
        objects, 2000, 32, snr=0.05, seed=2, device=device
    )
    power = initial_noise_power(particles)
    expected = 32 * 32 * truth.noise_variance
    ratio = power[0, 4:] / expected  # past the lowest shells, where the signal sits
    assert ratio.min() > 0.9
    assert ratio.max() < 1.1
