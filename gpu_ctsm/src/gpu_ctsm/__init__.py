"""Differentiable leaf components of CTSM-FATES.

Enable JAX double precision before constructing arrays for Fortran comparison.
This package does not yet provide a complete canopy or land timestep.
"""

from . import leaf, photosynthesis, rates

__all__ = ["leaf", "photosynthesis", "rates"]
