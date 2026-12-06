# torch-refinement-engine

Regularised-likelihood (MAP) 2D classification and 3D refinement for cryo-EM
in PyTorch, built from small composable pieces.

The expectation-maximisation loop of a RELION-style refinement is split along
its natural seams:

- **projectors**: a forward/adjoint pair `A`, `A^T` (2D in-plane rotation of
  2D references, central slices of 3D references);
- **pose grids**: in-plane and SO(3) rotations, and translations;
- **scorer**: the Gaussian log-likelihood of every particle against every
  class and pose, as two matrix multiplies;
- **posterior**: a softmax with class, offset and angular priors;
- **accumulator**: additive sufficient statistics (data and weight volumes,
  residual power, class mass);
- **M-step**: the regularised reconstruction and the noise, class and prior
  power updates.

Everything is validated against simulated ground-truth data
(`torch_refinement_engine.simulate`, compared with
`torch_refinement_engine.metrics`).

## 2D classification

```python
from torch_refinement_engine.classify2d import classify_2d
from torch_refinement_engine.simulate import GaussianBlobs, simulate_particles

objects = [GaussianBlobs.random(12, 2, radius=13, seed=s) for s in range(3)]
particles, truth = simulate_particles(objects, 1500, box=48, snr=0.05)
result = classify_2d(particles, n_classes=5)
result.model.references  # (1, 5, 48, 48) class averages
result.particles.classes  # most probable class of every particle
```

This package is in early development; its API will change.
