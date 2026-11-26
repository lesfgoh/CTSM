"""Carbon-only fragmenting litter, kgC per square metre of patch ground."""
from typing import NamedTuple
import jax


class FragmentingLitter(NamedTuple):
    above_wood: jax.Array  # (..., four CWD fuel classes)
    below_wood: jax.Array  # (..., four CWD classes, soil layer)
    leaf: jax.Array  # (..., three chemical classes: labile, cellulose, lignin)
    root: jax.Array  # (..., three chemical classes, soil layer)


class TissueLitterParameters(NamedTuple):
    woody: jax.Array  # (..., cohort)
    aboveground_fraction: jax.Array  # (..., cohort), allom_agb_frac
    leaf_chemistry: jax.Array  # (..., cohort, three chemical classes)
    root_chemistry: jax.Array
    fuel_fraction: jax.Array  # (..., cohort, four CWD classes), before DBH adjustment


class FragmentationParameters(NamedTuple):
    wood_rate: jax.Array  # (..., four CWD classes), per year
    fine_rate: jax.Array  # source dead-leaves fuel-class rate, per year
    max_rooting_index: jax.Array  # number of active soil layers, one based
