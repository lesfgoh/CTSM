"""Assemble the first snow-free source checkpoint from resolved producers."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..biogeochem.fates_npp_boundary import cold_patch_npp
from ..biogeochem.fates_patch_boundary import cold_patch_roots
from ..state.hydrology import CanopyWater
from ..state.vegetation import PatchVegetationMemory
from .clocked_carbon_day import initialize_clocked_carbon_day
from .phenology import initialize_environmental_site_memory
from .radiation_clock import cold_radiation_clock
from .source_carbon_phase import cold_source_carbon_phase
from .source_record_runner import SourceRecordCheckpoint


class ColdStartCheckpoint(NamedTuple):
    checkpoint: SourceRecordCheckpoint
    valid: jax.Array


def assemble_cold_source_checkpoint(cold_patch, land, biogeochemistry, prepare_optics,
        ground_optics, *, pft_capacity, start_day_of_year, start_time_of_day,
        land_timestep, decomposition_layers):
    """Bind the organized primary patch and optional spare slots to the clock.

    The caller supplies the reconstructed land and soil/methane pools plus
    a first-record optical producer. Its arguments are the accepted patch
    and site spread. All carbon and clock counters begin at zero.
    """
    patches = cold_patch.patches
    if patches.active.ndim != 1 or not patches.active.size:
        raise ValueError("cold start requires a fixed patch axis")
    capacity = patches.active.size
    if not isinstance(decomposition_layers, int) or decomposition_layers < 1:
        raise ValueError("positive decomposition layer capacity required")
    patch = jax.tree.map(lambda value: value[0], patches)
    plants = patch.cohorts.plants
    if land.auxiliary.conductance.shape != plants.diameter.shape:
        raise ValueError("land conductance must match cold cohort capacity")
    prepared = prepare_optics(patch, cold_patch.topology.spread)
    geometry = prepared.radiation_geometry
    cohort_shape = plants.diameter.shape
    if capacity > 1:
        geometry = jax.tree.map(lambda x: jnp.broadcast_to(x, (capacity,) + jnp.shape(x)), geometry)
        cohort_shape = (capacity,) + cohort_shape
    clock = cold_radiation_clock(geometry, ground=ground_optics)
    phase = cold_source_carbon_phase(cohort_shape, start_time_of_day, land_timestep)
    site = initialize_environmental_site_memory(land, plants, clock, pft_capacity,
        start_day_of_year, current_time_of_day=start_time_of_day,
        update_period=land_timestep, litter=patch.litter.pools,
        soil_litter_flux=jnp.zeros((3, decomposition_layers), dtype=plants.diameter.dtype),
        respiration_hold=patch.cohorts.memory.respiration, patch_npp=cold_patch_npp(capacity),
        patch_roots=cold_patch_roots(capacity, biogeochemistry.gas.gas.oxygen.unsaturated_stress.size))
    held = site.state._replace(demography=patches, patch_topology=cold_patch.topology)
    if capacity > 1:
        memory = held.land.auxiliary
        zero = jnp.zeros(capacity, dtype=plants.diameter.dtype)
        memory = PatchVegetationMemory(jnp.zeros(cohort_shape, dtype=zero.dtype),
            zero, jnp.broadcast_to(memory.temperature, zero.shape), memory.temperature_summary,
            jnp.where(patches.active[:, None], memory.pft_water_stress, 0.),
            CanopyWater(zero, zero))
        held = held._replace(land=held.land._replace(auxiliary=memory))
    ledger = initialize_clocked_carbon_day(held.land, clock, phase.state.buffer).ledger
    return ColdStartCheckpoint(SourceRecordCheckpoint(held, phase.state, biogeochemistry, ledger),
        cold_patch.valid & prepared.valid & jnp.all(clock.response.valid) & phase.valid & site.valid)
