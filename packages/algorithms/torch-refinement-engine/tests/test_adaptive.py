import torch

from torch_refinement_engine.data import ParticleStack
from torch_refinement_engine.fourier import n_shells, rfft_centered
from torch_refinement_engine.grids import AdaptiveGrid
from torch_refinement_engine.iteration import expectation
from torch_refinement_engine.masks import soft_mask
from torch_refinement_engine.mstep import prior_power_from_references
from torch_refinement_engine.noise import initial_noise_power
from torch_refinement_engine.projectors import Rotate2D
from torch_refinement_engine.simulate import GaussianBlobs, ctf_images
from torch_refinement_engine.state import ModelState, ParticleState


def test_adaptive_grid_structure():
    grid = AdaptiveGrid.inplane(6.0, 5.0, 2.0)
    assert grid.coarse.n_rotations == 60 and grid.fine.n_rotations == 120
    assert grid.fine.n_shifts == 81
    # children sit half a step either side of their parent
    offset = grid.fine.shifts - grid.coarse.shifts[grid.shift_parent]
    assert offset.abs().max() == 0.5
    torch.testing.assert_close(grid.rotation_children[3], torch.tensor([6, 7]))


def _setup(device, noise_std):
    box, n = 32, 96
    grid = AdaptiveGrid.inplane(20.0, 2.0, 2.0, device=device)
    objects = [
        GaussianBlobs.random(10, 2, radius=8, sigma_range=(1.2, 2.0), seed=s)
        for s in range(2)
    ]
    g = torch.Generator().manual_seed(0)
    k = torch.randint(0, 2, (n,), generator=g).to(device)
    r = torch.randint(0, grid.fine.n_rotations, (n,), generator=g).to(device)
    t = torch.randint(0, grid.fine.n_shifts, (n,), generator=g).to(device)
    images = torch.empty(n, box, box, device=device)
    for c in range(2):
        sel = torch.nonzero(k == c).squeeze(-1)
        images[sel] = objects[c].images(
            grid.fine.rotations[r[sel]], grid.fine.shifts[t[sel]], box
        )
    ctfs = ctf_images(0.8 + 1.2 * torch.rand(n, generator=g), 2.0, box).to(device)
    clean = torch.fft.fftshift(
        torch.fft.irfftn(rfft_centered(images, 2) * ctfs, s=(box, box)), dim=(-2, -1)
    )
    noisy = clean + noise_std * torch.randn(n, box, box, generator=g).to(device)
    particles = ParticleStack(noisy, ctfs, 2.0)
    refs = torch.stack([o.render(box, device=device) for o in objects])[None]
    mask = soft_mask(box, 2, 13.0, device=device)
    model = ModelState(
        references=refs,
        noise_power=initial_noise_power(particles, mask=mask),
        prior_power=prior_power_from_references(refs, 2, 2.0),
        class_weights=torch.full((2,), 0.5, device=device),
        offset_sigma=2.0,
        fftfreq_max=0.4,
    )
    assert model.noise_power.shape[-1] == n_shells(box)
    return particles, model, grid, mask, (k, r, t)


def test_adaptive_equals_exhaustive_when_nothing_is_pruned(device):
    particles, model, grid, mask, _ = _setup(device, noise_std=1.0)
    projector = Rotate2D(particles.box)
    results = []
    for search in [grid.fine, grid]:
        state = ParticleState.initial(len(particles), 2, device=device)
        stats, _ = expectation(
            particles,
            state,
            model,
            projector,
            search,
            batch_size=40,
            particle_mask=mask,
            coarse_fftfreq_max=0.2,
            adaptive_fraction=1.0,
        )
        results.append((stats, state))
    (ex, ex_state), (ad, ad_state) = results
    torch.testing.assert_close(ad.class_mass, ex.class_mass, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ad.data, ex.data, rtol=1e-3, atol=1e-2)
    torch.testing.assert_close(ad.residual_power, ex.residual_power, rtol=1e-4, atol=0)
    assert (ad_state.classes == ex_state.classes).all()
    torch.testing.assert_close(ad_state.offsets, ex_state.offsets)


def test_adaptive_finds_the_exhaustive_pose(device):
    """Pruned to 99.9% of the coarse mass, the best poses do not change."""
    particles, model, grid, mask, (k, r, t) = _setup(device, noise_std=0.3)
    states, summaries = [], []
    for search in [grid.fine, grid]:
        state = ParticleState.initial(len(particles), 2, device=device)
        _, summary = expectation(
            particles,
            state,
            model,
            Rotate2D(particles.box),
            search,
            batch_size=40,
            particle_mask=mask,
            coarse_fftfreq_max=0.2,
        )
        states.append(state)
        summaries.append(summary)
    exhaustive, adaptive = states
    assert (adaptive.classes == exhaustive.classes).all()
    torch.testing.assert_close(adaptive.rotations, exhaustive.rotations)
    torch.testing.assert_close(adaptive.offsets, exhaustive.offsets)
    # and those are (nearly all) the true poses
    right = torch.isclose(adaptive.rotations, grid.fine.rotations[r]).flatten(1).all(1)
    right &= torch.isclose(adaptive.offsets, grid.fine.shifts[t]).all(1)
    assert (adaptive.classes == k).all() and right.float().mean() > 0.95
    # a coarse pose or two per particle, not the whole grid
    assert summaries[1].mean_significant < 4
