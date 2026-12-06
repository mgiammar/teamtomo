import pytest
import torch

from torch_refinement_engine.accumulate import SufficientStats, accumulate
from torch_refinement_engine.data import ParticleStack
from torch_refinement_engine.estep import (
    Posterior,
    data_log_likelihood_constant,
    prepare_batch,
)
from torch_refinement_engine.fourier import n_shells, rfft_centered
from torch_refinement_engine.grids import (
    inplane_rotations,
    so3_rotations,
    translation_grid,
)
from torch_refinement_engine.mstep import (
    fourier_shell_correlation,
    mean_weight,
    prior_power_from_fsc,
    prior_power_from_references,
    reconstruct,
    resolution_shell,
    update_class_weights,
    update_noise_power,
    update_offset_sigma,
)
from torch_refinement_engine.projectors import CentralSlice3D, Rotate2D
from torch_refinement_engine.simulate import GaussianBlobs, ctf_images
from torch_refinement_engine.state import ParticleState


def _on_grid_particles(ndim, n, box, noise_std, device, seed=0, n_classes=1):
    """Particles at grid poses, with the indices of their poses."""
    objects = [
        GaussianBlobs.random(14, ndim, radius=8, sigma_range=(1.2, 2.0), seed=s)
        for s in range(n_classes)
    ]
    rotations = (inplane_rotations(10.0) if ndim == 2 else so3_rotations(20.0)).to(
        device
    )
    shifts = translation_grid(2.0, 1.0, device=device)
    g = torch.Generator().manual_seed(seed)
    k = torch.randint(0, n_classes, (n,), generator=g)
    r = torch.randint(0, rotations.shape[0], (n,), generator=g)
    t = torch.randint(0, shifts.shape[0], (n,), generator=g)
    images = torch.empty(n, box, box, device=device)
    for c in range(n_classes):
        sel = torch.nonzero(k == c).squeeze(-1)
        images[sel] = objects[c].images(rotations[r[sel]], shifts[t[sel]], box)
    ctfs = ctf_images(0.8 + 1.2 * torch.rand(n, generator=g), 2.0, box).to(device)
    clean = torch.fft.fftshift(
        torch.fft.irfftn(rfft_centered(images, 2) * ctfs, s=(box, box)), dim=(-2, -1)
    )
    noisy = clean + noise_std * torch.randn(n, box, box, generator=g).to(device)
    truth = torch.stack([o.render(box, device=device) for o in objects])
    return ParticleStack(noisy, ctfs, 2.0), rotations, shifts, (k, r, t), truth


def _one_hot(index, n_shifts, n_classes, n_rot, device):
    k, r, t = index
    n = k.shape[0]
    w = torch.zeros(n, n_shifts, n_classes, n_rot, device=device)
    w[torch.arange(n), t, k, r] = 1.0
    return Posterior(
        weights=w,
        log_evidence=torch.zeros(n, device=device),
        max_posterior=torch.ones(n, device=device),
        best=torch.stack([t, k, r], -1).to(device),
        n_significant=torch.ones(n, device=device),
    )


def _accumulate_known_poses(
    particles, rotations, shifts, index, projector, noise, halves=1, batch_size=None
):
    n = len(particles)
    n_classes = int(index[0].max()) + 1
    state = ParticleState.initial(
        n, projector.ndim, gold_standard=halves == 2, device=particles.device
    )
    stats = SufficientStats.zeros(
        projector, halves, n_classes, 1, device=particles.device
    )
    refs_unused = torch.zeros(
        n_classes, *(particles.box,) * projector.ndim, device=particles.device
    )
    prepared = projector.prepare(refs_unused)
    slices_full = projector.project(prepared, rotations).transpose(0, 1)  # (K, R, b, w)
    batch_size = batch_size or n
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(n, start + batch_size))
        batch = prepare_batch(particles, idx, state, noise, fftfreq_max=0.5)
        sub = tuple(i[idx] for i in index)
        post = _one_hot(
            sub, shifts.shape[0], n_classes, rotations.shape[0], particles.device
        )
        accumulate(
            stats,
            batch,
            post,
            batch.take(slices_full),
            rotations,
            shifts,
            projector,
            0.5,
            log_likelihood_constant=data_log_likelihood_constant(batch),
        )
    return stats


@pytest.mark.parametrize("ndim", [2, 3])
def test_known_poses_reconstruct_the_reference(device, ndim):
    """Build-order step 1: no search, the CTF-weighted average is the truth."""
    box = 32
    n = 400 if ndim == 2 else 3000
    particles, rotations, shifts, index, truth = _on_grid_particles(
        ndim, n, box, 0.0, device
    )
    projector = Rotate2D(box) if ndim == 2 else CentralSlice3D(box)
    noise = torch.ones(1, n_shells(box), device=device)
    stats = _accumulate_known_poses(
        particles, rotations, shifts, index, projector, noise
    )
    recon = reconstruct(stats, projector, prior_power=None)[0, 0]
    frc = fourier_shell_correlation(recon, truth[0], ndim)
    # noiseless: agreement limited only by the diagonal normalisation
    assert frc[: int(0.4 * box)].min() > 0.97


def test_batches_add_up(device):
    box = 24
    particles, rotations, shifts, index, _ = _on_grid_particles(
        2, 120, box, 0.1, device, n_classes=2
    )
    projector = Rotate2D(box)
    noise = torch.ones(1, n_shells(box), device=device)
    whole = _accumulate_known_poses(
        particles, rotations, shifts, index, projector, noise
    )
    parts = _accumulate_known_poses(
        particles, rotations, shifts, index, projector, noise, batch_size=50
    )
    for name in [
        "data",
        "weight",
        "class_mass",
        "residual_power",
        "residual_pixels",
        "offset_sq",
        "n_particles",
        "log_evidence",
    ]:
        torch.testing.assert_close(
            getattr(parts, name), getattr(whole, name), rtol=1e-4, atol=1e-3
        )
    summed = SufficientStats.zeros(projector, 1, 2, 1, device=device) + whole
    torch.testing.assert_close(summed.data, whole.data)


def test_noise_and_parameter_updates(device):
    """With the true poses, the residual power is the injected noise power."""
    box, noise_std = 32, 0.4
    particles, rotations, shifts, index, truth = _on_grid_particles(
        2, 600, box, noise_std, device, n_classes=2
    )
    projector = Rotate2D(box)
    noise = torch.ones(1, n_shells(box), device=device)
    stats = _accumulate_known_poses(
        particles, rotations, shifts, index, projector, noise
    )
    # residuals against the truth as the model: the noise
    refs = truth
    slices = projector.project(projector.prepare(refs), rotations).transpose(0, 1)
    state = ParticleState.initial(len(particles), 2, device=device)
    batch = prepare_batch(particles, torch.arange(len(particles)), state, noise, 0.5)
    post = _one_hot(index, shifts.shape[0], 2, rotations.shape[0], device)
    stats = SufficientStats.zeros(projector, 1, 2, 1, device=device)
    accumulate(
        stats, batch, post, batch.take(slices), rotations, shifts, projector, 0.5
    )
    power = update_noise_power(noise, stats)
    expected = box * box * noise_std**2
    ratio = power[0, 2:] / expected
    assert ratio.min() > 0.9 and ratio.max() < 1.1
    counts = torch.bincount(index[0], minlength=2).float()
    torch.testing.assert_close(
        update_class_weights(stats), (counts / counts.sum()).to(device)
    )
    # absolute shifts are the grid offsets (zero current offsets)
    true_sq = (shifts[index[2]] ** 2).sum()
    expected_sigma = (true_sq / (2 * len(particles))).sqrt().item()
    assert abs(update_offset_sigma(stats, minimum=0.0) - expected_sigma) < 1e-4


def test_prior_power_and_regularised_reconstruction(device):
    """A Wiener prior from the true power shrinks noise: better than none."""
    box, noise_std = 32, 2.0
    particles, rotations, shifts, index, truth = _on_grid_particles(
        2, 800, box, noise_std, device
    )
    projector = Rotate2D(box)
    noise = torch.full((1, n_shells(box)), box * box * noise_std**2, device=device)
    stats = _accumulate_known_poses(
        particles, rotations, shifts, index, projector, noise
    )
    tau2 = prior_power_from_references(truth[None], ndim=2)
    plain = reconstruct(stats, projector, prior_power=None)[0, 0]
    wiener = reconstruct(stats, projector, prior_power=tau2)[0, 0]
    err = lambda x: ((x - truth[0]).norm() / truth[0].norm()).item()  # noqa: E731
    assert err(wiener) < err(plain)
    assert err(wiener) < 0.25


def test_prior_power_from_fsc_and_resolution():
    fsc = torch.tensor([1.0, 0.99, 0.9, 0.5, 0.143, 0.05, 0.0])
    w = torch.full((7,), 4.0)
    tau2 = prior_power_from_fsc(fsc, w)
    torch.testing.assert_close(tau2[3], torch.tensor(0.25))  # SNR 1 / W 4
    assert (tau2[1:] <= tau2[:-1]).all()
    assert resolution_shell(fsc, 0.143) == 4
    assert resolution_shell(torch.ones(5), 0.5) == 4
    a = torch.randn(16, 16)
    torch.testing.assert_close(fourier_shell_correlation(a, a, 2), torch.ones(9))


def test_mean_weight_is_unpadded(device):
    """Padding dilutes the weight per pixel; mean_weight undoes it."""
    box = 24
    particles, rotations, shifts, index, _ = _on_grid_particles(
        3, 2000, box, 0.0, device
    )
    noise = torch.ones(1, n_shells(box), device=device)
    w1 = mean_weight(
        _accumulate_known_poses(
            particles, rotations, shifts, index, CentralSlice3D(box, pad=1.0), noise
        ),
        CentralSlice3D(box, pad=1.0),
    )
    w2 = mean_weight(
        _accumulate_known_poses(
            particles, rotations, shifts, index, CentralSlice3D(box, pad=2.0), noise
        ),
        CentralSlice3D(box, pad=2.0),
    )
    ratio = w2[0, 0, 2:10] / w1[0, 0, 2:10]
    assert ratio.min() > 0.8 and ratio.max() < 1.25
