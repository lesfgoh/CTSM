"""Per-cohort source leaf status and tissue elongation diagnostics."""
from typing import NamedTuple
import jax


class CohortPhenologyState(NamedTuple):
    status: jax.Array  # source leaves_off=1, leaves_on=2, leaves_shedding=3
    leaf_elongation: jax.Array
    root_elongation: jax.Array
    stem_elongation: jax.Array


class SitePhenologyState(NamedTuple):
    model_date: jax.Array  # continuous elapsed simulation day; cold starts at zero
    temperature_memory: jax.Array  # (...,10), degC, newest first
    liquid_memory: jax.Array  # (...,PFT,10), m3/m3, newest first
    suction_memory: jax.Array  # (...,PFT,10), mm, newest first
    chilling_days: jax.Array
    growing_degree_days: jax.Array
    cold_status: jax.Array
    cold_on_date: jax.Array
    cold_off_date: jax.Array
    cold_days_on: jax.Array
    cold_days_off: jax.Array
    cold_day_count: jax.Array
    drought_status: jax.Array  # (...,PFT)
    drought_on_date: jax.Array
    drought_off_date: jax.Array
    drought_days_on: jax.Array
    drought_days_off: jax.Array
    elongation: jax.Array
