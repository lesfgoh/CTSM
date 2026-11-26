"""Soil nitrogen concentrations, gN per cubic metre of decomposition layer."""
from typing import NamedTuple
import jax


class SoilNitrogenState(NamedTuple):
    organic: jax.Array  # (..., layer, six CENTURY pools)
    ammonium: jax.Array  # (..., layer)
    nitrate: jax.Array
