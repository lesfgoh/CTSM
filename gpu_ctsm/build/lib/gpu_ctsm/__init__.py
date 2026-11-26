"""Differentiable numerical components of CTSM-FATES.

Import :mod:`gpu_ctsm.leaf` after enabling JAX double precision. This package
does not yet provide a complete canopy or land timestep.
"""

from . import leaf

__all__ = ["leaf"]
