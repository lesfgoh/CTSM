"""Daily cohort carbon buffers; all masses are per individual, not per area."""
from typing import NamedTuple
import jax


class DailyCarbonState(NamedTuple):
    gross: jax.Array  # accumulated kgC/individual
    maintenance: jax.Array  # accumulated kgC/individual, including fixation cost
    nitrogen_fixation: jax.Array  # accumulated kgN/individual
    elapsed: jax.Array  # s in the current daily buffer


class CohortCarbonRates(NamedTuple):
    gross: jax.Array  # kgC/individual/s
    maintenance: jax.Array  # kgC/individual/s
    nitrogen_fixation: jax.Array  # kgN/individual/s


class CohortCarbonTotals(NamedTuple):
    gross: jax.Array  # kgC/individual, integrated once
    maintenance: jax.Array
    nitrogen_fixation: jax.Array  # kgN/individual


class CohortCarbonPools(NamedTuple):
    leaf: jax.Array  # kgC/individual; trailing PHYSICAL leaf-age axis
    fine_root: jax.Array
    sapwood: jax.Array
    structural: jax.Array
    storage: jax.Array
    reproduction: jax.Array


class CohortPlantState(NamedTuple):
    diameter: jax.Array  # cm; advanced by diameter correction/stature growth
    carbon: CohortCarbonPools
    phenology: object = None  # optional CohortPhenologyState; initialize before compiled trajectories
