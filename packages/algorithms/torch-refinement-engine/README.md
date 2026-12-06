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
(`torch_refinement_engine.simulate`).

This package is in early development; its API will change.
