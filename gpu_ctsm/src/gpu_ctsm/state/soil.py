"""Soil column state, trailing axis soil layer; leading axes independent columns."""
from typing import NamedTuple
import jax

class SoilState(NamedTuple):
    temperature: jax.Array  # K
    liquid: jax.Array  # kg/m2 layer = mm water, NOT volumetric fraction
    ice: jax.Array  # kg/m2 layer, currently rejected by unfrozen stepping
