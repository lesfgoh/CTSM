"""Explicit Swenson–Lawrence snow-cover history (not snow water storage)."""
from typing import NamedTuple
import jax


class SnowCoverState(NamedTuple):
    albedo_fraction: jax.Array
    flux_fraction: jax.Array
    depth: jax.Array  # m over covered area; unresolved zero-area store uses column depth
    integrated_snow: jax.Array  # mm, source history index; NOT an extra mass pool
