"""2D classification of EMPIAR-10028 (Pf 80S ribosome), RELION's benchmark.

RELION's benchmark command (relion/index.php/Benchmarks_&_computer_hardware)::

    relion_refine --i Particles/shiny_2sets.star --ctf --iter 25 --tau2_fudge 2
        --particle_diameter 360 --K 200 --zero_mask --oversampling 1
        --psi_step 6 --offset_range 5 --offset_step 2 --norm --scale
        --random_seed 0 --o class2d

i.e. 105,247 particles, 360 px at 1.34 A/px, 200 classes, 25 iterations,
T = 2, a 360 A mask, 3 degree / 1 pixel fine sampling within 5 pixels.

Usage::

    python empiar_10028_class2d.py /path/to/empiar-10028 out_dir \
        [--box 360] [--classes 200] [--iterations 25] [--particles N]

``/path/to/empiar-10028`` holds ``shiny_2sets.star`` and ``Particles/``
(https://ftp.ebi.ac.uk/empiar/world_availability/10028/data/Particles/).
Offsets and steps are given in the original 1.34 A pixels and rescaled
with ``--box``. Writes ``history.json``, ``classes.pt`` and ``classes.png``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from torch_refinement_engine.classify2d import classify_2d
from torch_refinement_engine.relion import (
    _particle_table,
    read_particles,
    read_star_loops,
)


def _stack_ok(path: Path, last_slot: int) -> bool:
    """The file is exactly as long as its header says and holds ``last_slot``."""
    import mrcfile

    try:
        with mrcfile.open(path, header_only=True, permissive=True) as mrc:
            h = mrc.header
            nx, ny, nz = int(h.nx), int(h.ny), int(h.nz)
            expected = 1024 + int(h.nsymbt) + nx * ny * nz * 4
    except (OSError, ValueError):
        return False
    return path.stat().st_size == expected and nz >= last_slot


def available_rows(star: Path) -> np.ndarray:
    """Rows of ``star`` whose stack files are intact (checked against headers)."""
    table, _ = _particle_table(read_star_loops(star))
    names = [name.split("@") for name in table["rlnImageName"]]
    last: dict[str, int] = {}
    for slot, f in names:
        last[f] = max(last.get(f, 0), int(slot))
    intact = {f for f, s in last.items() if _stack_ok(star.parent / f, s)}
    return np.array([i for i, (_, f) in enumerate(names) if f in intact])


def save_grid(references: torch.Tensor, weights: torch.Tensor, path: Path) -> None:
    """Class averages, most populated first, as a PNG grid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = torch.argsort(weights, descending=True)
    k = len(order)
    cols = min(20, k)
    rows = math.ceil(k / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols, rows * 1.1), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, order.tolist(), strict=False):
        ax.imshow(references[i].cpu().numpy(), cmap="gray")
        ax.set_title(f"{100 * weights[i]:.1f}%", fontsize=6)
    fig.tight_layout(pad=0.1)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    """Run the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--box", type=int, default=360)
    parser.add_argument("--classes", type=int, default=200)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--particles", type=int, default=None)
    parser.add_argument("--psi-step", type=float, default=6.0)
    parser.add_argument("--offset-range", type=float, default=5.0)
    parser.add_argument("--offset-step", type=float, default=2.0)
    parser.add_argument("--diameter", type=float, default=360.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--min-class-weight", type=float, default=0.0)
    parser.add_argument("--groups", action="store_true", help="per-micrograph noise")
    parser.add_argument(
        "--available", action="store_true", help="only fully downloaded stacks"
    )
    parser.add_argument("--centre", action="store_true", help="--center_classes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--host", action="store_true", help="keep the particles in host memory"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    star = args.data / "shiny_2sets.star"
    candidates = np.arange(105247)
    if args.available:
        candidates = available_rows(star)
    indices = None if not args.available else candidates
    if args.particles is not None and args.particles < len(candidates):
        rng = np.random.default_rng(args.seed)
        indices = np.sort(rng.choice(candidates, args.particles, replace=False))
    particles, _ = read_particles(
        star,
        box=args.box,
        indices=indices,
        device="cpu" if args.host else args.device,
        chunk_device=args.device,
        group_column="rlnGroupNumber" if args.groups else None,
    )
    scale = 360 / args.box
    load_time = time.time() - t0
    print(
        f"loaded {len(particles)} particles, box {particles.box}, "
        f"{particles.pixel_size:.3f} A/px, {particles.n_optics_groups} noise "
        f"groups in {load_time:.0f} s",
        flush=True,
    )

    start = time.time()
    last = [start]

    def report(iteration: int, result) -> None:
        h = result.history[-1]
        now = time.time()
        h["seconds"] = now - last[0]
        last[0] = now
        weights = torch.tensor(h["class_weights"])
        print(
            f"it {iteration + 1:2d}  {h['seconds']:6.0f} s  "
            f"limit {particles.pixel_size / max(h['fftfreq_used'], 1e-6):5.1f} A  "
            f"res {h['resolution']:5.1f} A  pmax {h['mean_max_posterior']:.3f}  "
            f"changes {h['class_changes']:.3f}  sigma {h['offset_sigma']:.2f}  "
            f"nonempty {(weights > 1e-3 / len(weights)).sum().item()}",
            flush=True,
        )

    result = classify_2d(
        particles,
        args.classes,
        n_iterations=args.iterations,
        particle_diameter=args.diameter,
        angular_step=args.psi_step,
        max_shift=args.offset_range / scale,
        shift_step=args.offset_step / scale,
        min_class_weight=args.min_class_weight,
        centre=args.centre,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        callback=report,
    )
    total = time.time() - start
    print(f"classification: {total / 3600:.2f} h", flush=True)
    refs = result.model.references[0].cpu()
    weights = result.model.class_weights.cpu()
    torch.save(
        {
            "references": refs,
            "class_weights": weights,
            "classes": result.particles.classes.cpu(),
            "offsets": result.particles.offsets.cpu(),
            "rotations": result.particles.rotations.cpu(),
            "pixel_size": particles.pixel_size,
        },
        args.out / "classes.pt",
    )
    (args.out / "history.json").write_text(
        json.dumps(
            {
                "args": {k: str(v) for k, v in vars(args).items()},
                "load_seconds": load_time,
                "seconds": total,
                "history": result.history,
            },
            indent=1,
        )
    )
    save_grid(refs, weights, args.out / "classes.png")


if __name__ == "__main__":
    main()
