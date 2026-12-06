import pytest
import torch

from torch_refinement_engine.fourier import (
    expand_shells,
    frequency_mask,
    irfft_centered,
    linear_gridding_correction,
    n_shells,
    rfft_centered,
    rfft_multiplicity,
    shell_index,
    shell_mean,
    shell_sum,
)


@pytest.mark.parametrize("shape", [(32, 32), (33, 33), (16, 16, 16), (15, 15, 15)])
def test_round_trip(shape):
    x = torch.randn(3, *shape, dtype=torch.float64)
    y = irfft_centered(rfft_centered(x, len(shape)), shape)
    torch.testing.assert_close(y, x)


def test_centre_pixel_is_the_origin():
    """A delta on the centre pixel has a flat, real transform."""
    x = torch.zeros(32, 32)
    x[16, 16] = 1.0
    f = rfft_centered(x, 2)
    torch.testing.assert_close(f, torch.ones_like(f))


@pytest.mark.parametrize("shape", [(32, 32), (33, 33), (16, 16, 16), (15, 15, 15)])
def test_multiplicity_gives_parseval(shape):
    """sum(m |X|^2) over the rfft is the full-transform sum, n * sum(x^2)."""
    x = torch.randn(*shape, dtype=torch.float64)
    f = rfft_centered(x, len(shape))
    m = rfft_multiplicity(shape).to(torch.float64)
    n = x.numel()
    torch.testing.assert_close((m * f.abs() ** 2).sum(), n * (x**2).sum())


def test_white_noise_power_is_n_s2():
    """E|N(k)|^2 = n_pixels * s^2 for white noise, the sigma2 convention."""
    torch.manual_seed(0)
    s = 0.7
    noise = s * torch.randn(4000, 24, 24, dtype=torch.float64)
    power = (rfft_centered(noise, 2).abs() ** 2).mean(dim=0)
    shells = shell_index((24, 24))
    profile = shell_mean(power, shells, 24)
    torch.testing.assert_close(
        profile[1:], torch.full_like(profile[1:], 24 * 24 * s**2), rtol=0.05, atol=0
    )


def test_shell_index_nyquist_and_corners():
    shells = shell_index((32, 32))
    assert shells[0, 0] == 0
    assert shells[0, 16] == 16  # Nyquist along x
    assert shells[16, 16] == 17  # the corner is past Nyquist
    assert n_shells(32) == 17


def test_padded_grid_shares_the_image_shells():
    """A grid padded twofold, counted in image units, matches the image."""
    image = shell_index((16, 16))
    padded = shell_index((32, 32), image_side=16)
    # every other frequency of the padded grid is a frequency of the image
    torch.testing.assert_close(padded[::2, ::2], image)


def test_shell_sum_mean_and_expand():
    shells = shell_index((16, 16))
    ones = torch.ones(2, 16, 9)
    counts = shell_sum(ones, shells, 16)
    assert counts.shape == (2, 9)
    assert counts[0, 0] == 1  # the DC pixel alone
    torch.testing.assert_close(shell_mean(3 * ones, shells, 16), 3 * torch.ones(2, 9))
    profile = torch.arange(9.0)
    grid = expand_shells(profile, shells)
    torch.testing.assert_close(shell_mean(grid, shells, 16), profile)


def test_frequency_mask():
    mask = frequency_mask((32, 32), 0.25)
    radius_px = torch.tensor([0, 8, 9])
    assert mask[0, radius_px].tolist() == [True, True, False]


def test_gridding_correction_is_one_at_the_centre():
    g = linear_gridding_correction(16, 3)
    assert g.shape == (16, 16, 16)
    assert g[8, 8, 8] == 1.0
    # (2 / pi)^2 per axis at the box edge, cubed at the corner
    torch.testing.assert_close(g.min(), torch.tensor((2 / torch.pi) ** 6))
