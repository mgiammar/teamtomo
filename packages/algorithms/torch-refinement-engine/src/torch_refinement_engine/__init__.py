"""Regularised-likelihood 2D classification and 3D refinement for cryo-EM.

The engine is built from small, composable pieces that each do one step of
the expectation-maximisation loop of a regularised-likelihood (MAP) refinement:
a projector pair (forward ``A`` and adjoint ``A^T``), a Gaussian scorer, a
posterior, an accumulator of additive sufficient statistics and an M-step.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-refinement-engine")
except PackageNotFoundError:
    __version__ = "uninstalled"
