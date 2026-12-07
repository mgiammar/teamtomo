import mrcfile
import numpy as np
import pytest
import torch

from torch_refinement_engine.fourier import rfft_centered
from torch_refinement_engine.relion import fourier_crop, read_particles, read_star_loops
from torch_refinement_engine.simulate import GaussianBlobs, ctf_images

OLD_STYLE = """
data_

loop_
_rlnVoltage #1
_rlnDefocusU #2
_rlnDefocusV #3
_rlnDefocusAngle #4
_rlnSphericalAberration #5
_rlnDetectorPixelSize #6
_rlnMagnification #7
_rlnAmplitudeContrast #8
_rlnImageName #9
_rlnGroupNumber #10
"""

NEW_STYLE = """
data_optics

loop_
_rlnOpticsGroup
_rlnVoltage
_rlnSphericalAberration
_rlnAmplitudeContrast
_rlnImagePixelSize
1 300.0 2.0 0.1 1.5

data_particles

loop_
_rlnImageName
_rlnDefocusU
_rlnDefocusV
_rlnDefocusAngle
_rlnOpticsGroup
"""


@pytest.fixture
def stack(tmp_path):
    rng = np.random.default_rng(0)
    images = rng.normal(size=(5, 32, 32)).astype(np.float32)
    with mrcfile.new(tmp_path / "parts.mrcs") as mrc:
        mrc.set_data(images)
    return tmp_path, images


def test_read_old_style_star_with_a_bad_row(stack):
    root, images = stack
    rows = [
        f"300 {12000 + 1000 * i} {11000 + 1000 * i} 30 2.0 15.0 100000 0.1 "
        f"{i + 1:06d}@parts.mrcs {1 + i % 2}"
        for i in range(5)
    ]
    rows[2] += " 9"  # a stray field, as in EMPIAR-10028's STAR file
    (root / "p.star").write_text(OLD_STYLE + "\n".join(rows) + "\n")
    with pytest.warns(UserWarning, match="extra fields"):
        blocks = read_star_loops(root / "p.star")
    assert len(blocks[""]["rlnImageName"]) == 5
    with pytest.warns(UserWarning):
        particles, table = read_particles(
            root / "p.star", indices=np.array([4, 1]), group_column="rlnGroupNumber"
        )
    assert particles.pixel_size == pytest.approx(1.5)
    torch.testing.assert_close(particles.images, torch.from_numpy(images[[4, 1]]))
    assert particles.optics_groups.tolist() == [0, 1]
    assert table["rlnImageName"][0].startswith("000005@")
    # RELION's CTF (inverted particles): the negative of torch-ctf's
    expected = ctf_images(
        torch.tensor([1.55, 1.25]),
        1.5,
        32,
        astigmatism=torch.tensor([0.05, 0.05]),
        astigmatism_angle=torch.tensor([30.0, 30.0]),
        voltage=300.0,
        spherical_aberration=2.0,
        amplitude_contrast=0.1,
    )
    torch.testing.assert_close(particles.ctfs, -expected)
    assert particles.ctfs[0, 0, 0] > 0


def test_read_new_style_star_and_crop(stack):
    root, images = stack
    rows = [f"{i + 1:06d}@parts.mrcs 15000 14000 0 1" for i in range(5)]
    (root / "p.star").write_text(NEW_STYLE + "\n".join(rows) + "\n")
    particles, _ = read_particles(root / "p.star", box=16)
    assert particles.box == 16 and particles.pixel_size == pytest.approx(3.0)
    torch.testing.assert_close(
        particles.images, fourier_crop(torch.from_numpy(images), 16)
    )


def test_fourier_crop_keeps_low_frequencies():
    blob = GaussianBlobs.random(5, 2, radius=6, sigma_range=(3.0, 4.0), seed=1)
    big = blob.render(64)[None]
    small = fourier_crop(big, 32)
    # same object at twice the pixel size: low frequencies agree
    f_big = rfft_centered(big, 2)
    f_small = rfft_centered(small, 2)
    torch.testing.assert_close(
        f_small[..., :8, :8] * 4, f_big[..., :8, :8], rtol=1e-4, atol=1e-3
    )
    # densities, not integrals: the mean is unchanged
    assert small.mean().item() == pytest.approx(big.mean().item(), rel=1e-4)
