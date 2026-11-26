"""Explicit normalized optical memory at host record boundaries."""
from typing import NamedTuple
import jax
from ..radiation.norman import NormanInputs,NormanOutput


class RadiationClock(NamedTuple):
    geometry: NormanInputs
    response: NormanOutput
    step: jax.Array  # completed host records, independent of adaptive substeps
    updates: jax.Array
    cold_start: jax.Array
    initial_defaults: jax.Array
    ground: object = None  # optional source soil/snow optical snapshot, fixed PyTree
    snow: object = None  # optional cached SNICAR response, fixed capacity
    snow_initialized: jax.Array = False  # false for source spval cold factors
