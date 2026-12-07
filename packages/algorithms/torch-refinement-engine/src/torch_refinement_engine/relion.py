"""Read RELION particle stacks: STAR metadata, MRC stacks and CTFs.

:func:`read_star_loops` parses the ``loop_`` blocks of a STAR file
tolerantly (rows with extra trailing fields, as in some EMPIAR depositions,
keep their declared columns); :func:`read_particles` turns a particle STAR
file into a :class:`~torch_refinement_engine.data.ParticleStack`, reading
only the stacks it needs and Fourier-cropping the images to a smaller box
on the way. Both the RELION 3.1+ layout (``data_optics`` and
``data_particles``) and the older single-table layout are understood.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import mrcfile
import numpy as np
import torch

from .data import ParticleStack
from .fourier import irfft_centered, rfft_centered
from .simulate import ctf_images


def read_star_loops(path: str | Path) -> dict[str, dict[str, list[str]]]:
    """``{block: {column: values}}`` for every ``loop_`` block of a STAR file.

    Values are kept as strings. Rows with more fields than columns keep the
    first ones (with a warning); shorter rows raise.
    """
    blocks: dict[str, dict[str, list[str]]] = {}
    name = ""
    columns: list[str] = []
    in_loop = False
    extra = 0
    table: dict[str, list[str]] = {}
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("data_"):
                name, columns, in_loop = line[5:], [], False
                continue
            if line.startswith("loop_"):
                in_loop, columns = True, []
                table = blocks.setdefault(name, {})
                continue
            if not in_loop:
                continue
            if line.startswith("_"):
                column = line.split()[0][1:]
                columns.append(column)
                table[column] = []
                continue
            fields = line.split()
            if len(fields) < len(columns):
                raise ValueError(f"short row in block {name!r} of {path}: {line}")
            extra += len(fields) > len(columns)
            for column, value in zip(columns, fields, strict=False):
                table[column].append(value)
    if extra:
        warnings.warn(
            f"{extra} row(s) of {path} had extra fields; they were ignored",
            stacklevel=2,
        )
    return blocks


@dataclass
class Optics:
    """Per-particle optics from a STAR file (arrays of length ``n``).

    Attributes
    ----------
    pixel_size : float
        Pixel size of the stored images in Angstroms (one value for all).
    voltage, spherical_aberration, amplitude_contrast : np.ndarray
        kV, mm and fraction.
    defocus_u, defocus_v, defocus_angle : np.ndarray
        Angstroms and degrees, RELION's conventions.
    optics_group : np.ndarray
        Zero-based optics group of each particle.
    """

    pixel_size: float
    voltage: np.ndarray
    spherical_aberration: np.ndarray
    amplitude_contrast: np.ndarray
    defocus_u: np.ndarray
    defocus_v: np.ndarray
    defocus_angle: np.ndarray
    optics_group: np.ndarray


def _particle_table(
    blocks: dict[str, dict[str, list[str]]],
) -> tuple[dict[str, list[str]], dict[str, list[str]] | None]:
    if "particles" in blocks:
        return blocks["particles"], blocks.get("optics")
    for table in blocks.values():
        if "rlnImageName" in table:
            return table, None
    raise ValueError("no particle table (with rlnImageName) in the STAR file")


def particle_optics(
    particles: dict[str, list[str]], optics: dict[str, list[str]] | None
) -> Optics:
    """Optics of every particle, from either STAR layout."""
    n = len(particles["rlnImageName"])

    def column(name: str, default: float | None = None) -> np.ndarray:
        if name in particles:
            return np.asarray(particles[name], dtype=np.float64)
        if optics is not None and name in optics:
            group_of = {g: i for i, g in enumerate(optics["rlnOpticsGroup"])}
            groups = particles.get("rlnOpticsGroup", ["1"] * n)
            values = np.asarray(optics[name], dtype=np.float64)
            return values[[group_of[g] for g in groups]]
        if default is not None:
            return np.full(n, default)
        raise KeyError(name)

    if optics is not None:
        names = ["rlnImagePixelSize", "rlnPixelSize"]
        name = next(c for c in names if c in optics)
        pixel = np.asarray(optics[name], dtype=np.float64)
        groups = np.asarray(particles.get("rlnOpticsGroup", ["1"] * n), dtype=int)
        optics_group = np.unique(groups, return_inverse=True)[1]
    else:
        detector = column("rlnDetectorPixelSize")
        magnification = column("rlnMagnification")
        pixel = 1e4 * detector / magnification
        optics_group = np.zeros(n, dtype=int)
    if np.ptp(pixel) > 1e-3:
        raise ValueError("particles with different pixel sizes are not supported")
    return Optics(
        pixel_size=float(pixel[0]),
        voltage=column("rlnVoltage"),
        spherical_aberration=column("rlnSphericalAberration"),
        amplitude_contrast=column("rlnAmplitudeContrast"),
        defocus_u=column("rlnDefocusU"),
        defocus_v=column("rlnDefocusV"),
        defocus_angle=column("rlnDefocusAngle", 0.0),
        optics_group=optics_group,
    )


def fourier_crop(images: torch.Tensor, box: int) -> torch.Tensor:
    """Downsample centred ``(n, b, b)`` images to ``(n, box, box)``.

    Keeps the frequencies below the new Nyquist and rescales so pixel
    values (densities, not integrals) are unchanged.
    """
    b = images.shape[-1]
    if box == b:
        return images
    if box > b:
        raise ValueError(f"cannot crop {b} to a larger box {box}")
    f = rfft_centered(images, 2)
    half = box // 2
    rows = torch.cat([f[..., :half, : half + 1], f[..., b - half :, : half + 1]], -2)
    return irfft_centered(rows, (box, box)) * (box / b) ** 2


def read_particles(
    star: str | Path,
    root: str | Path | None = None,
    box: int | None = None,
    indices: np.ndarray | None = None,
    device: torch.device | str | None = None,
    chunk_device: torch.device | str | None = None,
    group_column: str | None = None,
    inverted: bool = True,
) -> tuple[ParticleStack, dict[str, list[str]]]:
    """Load a RELION particle STAR file into a :class:`ParticleStack`.

    Parameters
    ----------
    star : str | Path
        The particle STAR file.
    root : str | Path | None
        Directory image names are relative to; the STAR file's directory by
        default.
    box : int | None
        Fourier-crop the images to this box (the pixel size grows by the
        same factor); the stored box by default.
    indices : np.ndarray | None
        Rows of the particle table to load, all by default.
    device : torch.device | str | None
        Where the stack is kept.
    chunk_device : torch.device | str | None
        Where each file's images are cropped (a GPU makes this fast);
        ``device`` by default.
    group_column : str | None
        Column giving each particle its noise group (``optics_groups`` of
        the stack), e.g. ``rlnGroupNumber`` for RELION 2's per-micrograph
        noise spectra; the optics groups by default.
    inverted : bool
        The particles are contrast-inverted (protein white), as RELION
        extracts them; their CTF is then RELION's, the negative of
        :func:`torch_ctf.calculate_ctf_2d`'s, so references come out
        positive.

    Returns
    -------
    tuple[ParticleStack, dict[str, list[str]]]
        The particles (CTFs from the STAR file's defocus and optics) and the
        particle table's rows that were loaded.
    """
    star = Path(star)
    root = star.parent if root is None else Path(root)
    particles, optics_table = _particle_table(read_star_loops(star))
    n_all = len(particles["rlnImageName"])
    rows = np.arange(n_all) if indices is None else np.asarray(indices)
    optics = particle_optics(particles, optics_table)
    names = [particles["rlnImageName"][i].split("@") for i in rows]
    by_file: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for out, (slot, path) in enumerate(names):
        by_file[path].append((out, int(slot) - 1))
    chunk_device = device if chunk_device is None else chunk_device
    stack: torch.Tensor | None = None
    for path, members in by_file.items():
        with mrcfile.mmap(root / path, mode="r", permissive=True) as mrc:
            data = mrc.data if mrc.data.ndim == 3 else mrc.data[None]
            slots = [s for _, s in members]
            images = torch.from_numpy(np.asarray(data[slots], dtype=np.float32))
        stored = images.shape[-1]
        side = stored if box is None else box
        images = fourier_crop(images.to(chunk_device), side).to(device)
        if stack is None:
            stack = torch.empty(len(rows), side, side, device=device)
        stack[[o for o, _ in members]] = images
    assert stack is not None
    stored_pixel = optics.pixel_size
    side = stack.shape[-1]
    pixel_size = stored_pixel * stored / side
    ctfs = torch.empty(len(rows), side, side // 2 + 1, device=device)
    for start in range(0, len(rows), 4096):
        o = rows[start : start + 4096]
        ctfs[start : start + len(o)] = ctf_images(
            defocus=torch.as_tensor(
                (optics.defocus_u[o] + optics.defocus_v[o]) / 2e4, dtype=torch.float32
            ),
            pixel_size=pixel_size,
            box=side,
            astigmatism=torch.as_tensor(
                (optics.defocus_u[o] - optics.defocus_v[o]) / 2e4, dtype=torch.float32
            ),
            astigmatism_angle=torch.as_tensor(
                optics.defocus_angle[o], dtype=torch.float32
            ),
            voltage=float(optics.voltage[o[0]]),
            spherical_aberration=float(optics.spherical_aberration[o[0]]),
            amplitude_contrast=float(optics.amplitude_contrast[o[0]]),
        ).to(device)
    if inverted:
        ctfs = -ctfs
    groups = optics.optics_group[rows]
    if group_column is not None:
        labels = np.asarray([particles[group_column][i] for i in rows])
        groups = np.unique(labels, return_inverse=True)[1]
    table = {k: [v[i] for i in rows] for k, v in particles.items()}
    return (
        ParticleStack(
            images=stack,
            ctfs=ctfs,
            pixel_size=pixel_size,
            optics_groups=torch.as_tensor(groups, device=device),
        ),
        table,
    )
