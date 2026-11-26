"""Snow-free physical land stores for the historical cold checkpoint."""
import jax.numpy as jnp

from ..state.evolving_land import EvolvingLandState
from ..state.hydrology import CanopyWater, SnowState, SurfaceWater, WaterCycleState
from ..state.snow_cover import SnowCoverState
from ..state.vegetation import VegetationMemory


def cold_start_land(soil, *, cohort_capacity, pft_capacity):
    """Build a pointwise cold land state from the validated soil initializer.

    WaterStateType%InitCold zeros pond and canopy stores. The selected
    snow-free input has neither resolved nor unresolved snow. Environmental
    temperature and its daily summary are initialized by checkpoint assembly.
    """
    if soil.soil.temperature.ndim != 1 or not bool(soil.valid):
        raise ValueError("valid pointwise cold soil required")
    if any(not isinstance(n, int) or n < 1 for n in (cohort_capacity, pft_capacity)):
        raise ValueError("positive cohort and PFT capacities required")
    dtype = soil.soil.temperature.dtype
    zero = jnp.zeros((), dtype=dtype)
    stores = WaterCycleState(soil.soil, CanopyWater(zero, zero),
        SurfaceWater(zero, zero), SnowState(zero, zero, zero), soil.aquifer)
    vegetation = VegetationMemory(jnp.zeros(cohort_capacity, dtype=dtype), zero,
        pft_water_stress=jnp.ones(pft_capacity, dtype=dtype))
    return EvolvingLandState(stores, SnowCoverState(zero, zero, zero, zero), zero,
        jnp.asarray(False), vegetation)
