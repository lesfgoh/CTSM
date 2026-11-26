"""Explicit surface/snow/deep-aquifer stores; masses are kg/m2 (mm water)."""
from typing import NamedTuple
import jax
from .soil import SoilState


class CanopyWater(NamedTuple):
    liquid: jax.Array
    snow: jax.Array


class SurfaceWater(NamedTuple):
    water: jax.Array
    enthalpy: jax.Array  # J/m2, relative to liquid water at 273.15 K


class SnowState(NamedTuple):
    water: jax.Array  # total liquid+ice mass
    enthalpy: jax.Array  # J/m2, liquid at 273.15 K is zero; ice contributes -Lf * ice mass
    depth: jax.Array  # m; one bulk layer, not adaptive snow topology


class SnowLayers(NamedTuple):
    """Fixed-capacity top-to-bottom snow layers; empty trailing slots are zero."""
    water: jax.Array  # kg/m2, trailing layer axis
    enthalpy: jax.Array  # J/m2, trailing layer axis
    depth: jax.Array  # m, trailing layer axis


class AquiferState(NamedTuple):
    water: jax.Array
    water_table_depth: jax.Array  # m below surface; in-soil tables need groundwater_parameters
    temperature: jax.Array  # K; liquid groundwater sensible-enthalpy accounting


class WaterCycleState(NamedTuple):
    soil: SoilState
    canopy: CanopyWater
    surface: SurfaceWater
    snow: SnowState | SnowLayers
    aquifer: AquiferState
