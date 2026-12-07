import pytest
import torch

from torch_refinement_engine.classes import reseed_small_classes
from torch_refinement_engine.classify2d import classify_2d
from torch_refinement_engine.masks import soft_mask
from torch_refinement_engine.metrics import (
    align_2d,
    aligned_frc,
    class_assignment_accuracy,
    confusion_matrix,
    match_classes,
)
from torch_refinement_engine.simulate import (
    GaussianBlobs,
    rotation_matrices_2d,
    simulate_particles,
)
from torch_refinement_engine.state import ModelState


def test_soft_mask():
    mask = soft_mask(32, 2, radius=10.0, edge=4.0)
    assert mask[16, 16] == 1.0
    assert mask[0, 0] == 0.0
    # RELION's convention: the soft edge lies outside the radius
    assert mask[16, 16 + 10] == 1.0
    assert mask[16, 16 + 12] == pytest.approx(0.5)
    assert mask[16, 16 + 14] == 0.0
    assert soft_mask(16, 3, radius=5.0).shape == (16, 16, 16)


def test_match_classes_undoes_a_relabelling():
    true = torch.randint(0, 4, (200,), generator=torch.Generator().manual_seed(0))
    perm = torch.tensor([2, 0, 3, 1])
    predicted = torch.argsort(perm)[true]  # predicted label p means true perm[p]
    torch.testing.assert_close(match_classes(predicted, true, 4), perm)
    assert class_assignment_accuracy(predicted, true, 4) == 1.0
    cm = confusion_matrix(predicted, true, 4, 4)
    assert cm.sum() == 200 and (cm > 0).sum() == 4


def test_align_2d_recovers_rotation_and_shift(device):
    blobs = GaussianBlobs.random(12, 2, radius=13, sigma_range=(1.5, 3.0), seed=0)
    reference = blobs.render(48, device=device)
    angles = torch.tensor([30.0, -77.0])
    shifts = torch.tensor([[2.0, -3.0], [0.0, 4.0]], device=device)
    images = blobs.images(rotation_matrices_2d(angles).to(device), shifts, 48)
    aligned, rotations, applied = align_2d(images, reference)
    found = torch.rad2deg(torch.atan2(rotations[:, 1, 0], rotations[:, 0, 0]))
    torch.testing.assert_close(found.cpu(), -angles, atol=0.6, rtol=0)
    # the shift applied after the inverse rotation is -R^T t
    expected = -torch.einsum("nji,nj->ni", rotation_matrices_2d(angles), shifts.cpu())
    torch.testing.assert_close(applied.cpu(), expected, atol=0.1, rtol=0)
    error = (aligned - reference).norm(dim=(-2, -1)) / reference.norm()
    assert error.max() < 0.05
    assert aligned_frc(images, reference)[:, :20].min() > 0.9


def test_reseed_small_classes_splits_the_heaviest():
    refs = torch.randn(1, 3, 16, 16)
    model = ModelState(
        references=refs.clone(),
        noise_power=torch.ones(1, 9),
        prior_power=torch.arange(27.0).reshape(1, 3, 9),
        class_weights=torch.tensor([0.6, 0.39, 0.01]),
        offset_sigma=1.0,
        fftfreq_max=0.25,
    )
    reseeded = reseed_small_classes(model, min_weight=0.05)
    assert reseeded == [2]
    # the two halves of the split straddle the old heaviest reference
    torch.testing.assert_close(
        0.5 * (model.references[0, 0] + model.references[0, 2]), refs[0, 0]
    )
    assert not torch.allclose(model.references[0, 0], model.references[0, 2])
    torch.testing.assert_close(model.references[0, 1], refs[0, 1])
    torch.testing.assert_close(model.prior_power[0, 2], model.prior_power[0, 0])
    torch.testing.assert_close(
        model.class_weights, torch.tensor([0.3, 0.39, 0.3]) / 0.99
    )
    assert reseed_small_classes(model, min_weight=0.05) == []


def _blob_classes(n_classes, radius, sigma_range):
    return [
        GaussianBlobs.random(10, 2, radius=radius, sigma_range=sigma_range, seed=s)
        for s in range(n_classes)
    ]


def test_classify_2d_recovers_simulated_classes(device):
    """Build-order step 2: three classes, unknown poses, no initial model."""
    box = 32
    objects = _blob_classes(3, radius=8, sigma_range=(1.2, 2.0))
    particles, truth = simulate_particles(
        objects, 600, box, snr=0.1, max_shift=2.0, seed=1, device=device
    )
    result = classify_2d(particles, 3, n_iterations=12, angular_step=10.0)
    assert class_assignment_accuracy(result.particles.classes, truth.classes, 3) > 0.98
    # each class average matches its true object once aligned
    mapping = match_classes(result.particles.classes, truth.classes, 3)
    for k in range(3):
        reference = objects[int(mapping[k])].render(box, device=device)
        frc = aligned_frc(result.model.references[0, k : k + 1], reference, 5.0)[0]
        assert frc[1:6].min() > 0.8
    history = result.history
    assert len(history) == 12
    assert history[-1]["mean_max_posterior"] > history[0]["mean_max_posterior"]
    assert history[-1]["fftfreq_max"] >= history[0]["fftfreq_max"]
    assert sum(history[-1]["class_weights"]) == pytest.approx(1.0)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n_true", "n_classes", "snr", "n"),
    [(3, 3, 0.05, 1500), (5, 8, 0.05, 3000), (5, 8, 0.02, 5000)],
)
def test_classify_2d_low_snr(n_true, n_classes, snr, n):
    """Exact and over-provisioned class counts at low SNR, several seeds.

    With more classes than objects, every object must own a pure class.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    box = 48
    objects = _blob_classes(n_true, radius=13, sigma_range=(1.5, 3.0))
    particles, truth = simulate_particles(
        objects, n, box, snr=snr, max_shift=3.0, seed=1, device=device
    )
    for seed in range(4):
        result = classify_2d(particles, n_classes, seed=seed)
        counts = confusion_matrix(
            result.particles.classes, truth.classes, n_classes, n_true
        ).float()
        purity = counts.amax(1).sum() / counts.sum()
        big = counts.sum(1) > 0.02 * counts.sum()
        owners = set(counts.argmax(1)[big].tolist())
        assert len(owners) == n_true, (seed, counts)
        assert purity > (0.97 if snr >= 0.05 else 0.9), (seed, counts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_classify_2d_from_host_memory():
    """A stack in host memory, computed on the GPU, gives the same result."""
    objects = _blob_classes(2, radius=8, sigma_range=(1.2, 2.0))
    particles, _ = simulate_particles(
        objects, 200, 32, snr=0.2, max_shift=2.0, seed=1, device="cpu"
    )
    kwargs = {"n_iterations": 4, "angular_step": 20.0, "max_shift": 2.0}
    on_gpu = classify_2d(particles.to("cuda"), 2, **kwargs)
    from_host = classify_2d(particles, 2, device="cuda", **kwargs)
    assert from_host.model.references.device.type == "cuda"
    assert (from_host.particles.classes == on_gpu.particles.classes).all()
    torch.testing.assert_close(
        from_host.model.references, on_gpu.model.references, rtol=1e-3, atol=1e-3
    )
