"""Accepted vegetation coupling diagnostics and source running-summary memory."""
from typing import NamedTuple
import jax


class VegetationMemory(NamedTuple):
    conductance: jax.Array
    snow_cover: jax.Array  # accepted interception diagnostic, before canopy energy
    temperature: object = None  # latest accepted canopy-energy temperature, K
    temperature_summary: object = None  # optional source fixed-window tveg24
    pft_water_stress: object = None  # optional accepted per-PFT root stress


class PatchVegetationMemory(NamedTuple):
    conductance: jax.Array  # patch by cohort
    snow_cover: jax.Array  # patch
    temperature: object = None
    temperature_summary: object = None
    pft_water_stress: object = None
    canopy_water: object = None  # patch-local stores per unit patch area
