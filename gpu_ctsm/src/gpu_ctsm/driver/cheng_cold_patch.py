"""Primary-land patch stocks before cold-start canopy organization."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..biogeochem.litter import cold_fragmenting_litter
from ..demography.canopy import CanopyMemory
from ..demography.patch_area import patch_numbers
from ..demography.patch_fusion import PatchState, patch_state_valid
from ..demography.patch_history import initialize_patch_histories
from ..demography.patch_litter import PatchLitter
from ..demography.patch_spawning import CreatedPatch
from ..demography.seeds import DefaultSeedBank
from ..state.environment import SourcePatchTopology


class ColdStartPatch(NamedTuple):
    patches: PatchState
    topology: SourcePatchTopology
    valid: jax.Array


def create_cheng_treefall_patch(template, area, landuse, label, identifier,
                                history_definitions, time_of_day):
    """Create an empty receiver with native patch history and litter defaults."""
    cohorts = jax.tree.map(jnp.zeros_like, template.cohorts)
    cohorts = cohorts._replace(pft=jnp.full_like(cohorts.pft, -1))
    histories = initialize_patch_histories(history_definitions,
        template.litter.seeds.viable.size, time_of_day)
    patch = template._replace(identifier=jnp.asarray(identifier, template.identifier.dtype),
        active=jnp.asarray(True), area=area, age=jnp.zeros_like(template.age),
        anthropogenic_age=jnp.full_like(template.anthropogenic_age, -1.e36),
        landuse=jnp.asarray(landuse, template.landuse.dtype),
        nocomp_label=jnp.asarray(label, template.nocomp_label.dtype),
        layers=jnp.ones_like(template.layers), zstar=jnp.zeros_like(template.zstar),
        cohorts=cohorts, canopy=jax.tree.map(jnp.zeros_like, template.canopy),
        litter=jax.tree.map(jnp.zeros_like, template.litter), extra={"histories": histories.state})
    return CreatedPatch(patch, histories.valid)


def cold_start_primary_patch(site_area, cohorts, enabled, initial_seed,
        history_definitions, time_of_day, *, patch_capacity, soil_layers, landuse=1):
    """Assemble the competitive, no-LUH, default-regeneration C12 patch.

    EDInitMod%init_patches uses the full site area and age zero. C12
    NewRecruitTotalStoichiometry is one, so init_seed is the viable seed
    stock in kgC/m². Initial crown areas are pending the canopy organizer.
    """
    if not isinstance(patch_capacity, int) or patch_capacity < 1:
        raise ValueError("positive static patch capacity required")
    if not isinstance(soil_layers, int) or soil_layers < 1:
        raise ValueError("positive static soil layer count required")
    enabled = jnp.asarray(enabled, dtype=bool)
    initial_seed = jnp.asarray(initial_seed)
    if enabled.ndim != 1 or not enabled.size or initial_seed.shape != enabled.shape:
        raise ValueError("matching PFT seed and mask vectors required")

    n = enabled.size
    inventory = cohorts.inventory
    zeros = jnp.zeros(n, dtype=inventory.number.dtype)
    empty_litter = cold_fragmenting_litter(soil_layers, dtype=zeros.dtype)
    seeds = DefaultSeedBank(jnp.where(enabled, initial_seed, zeros), zeros)
    litter = PatchLitter(empty_litter, empty_litter, empty_litter, seeds,
        zeros, zeros, DefaultSeedBank(zeros, zeros), zeros)
    histories = initialize_patch_histories(history_definitions, n, time_of_day)
    integer = lambda x: jnp.asarray(x, dtype=jnp.int32)
    patch = PatchState(integer(1), jnp.asarray(True), jnp.asarray(site_area),
        jnp.asarray(0.), jnp.asarray(-1.e36), integer(landuse), integer(-9999),
        integer(1), jnp.asarray(0.), inventory, CanopyMemory(
            jnp.zeros_like(inventory.number), inventory.canopy_layer.astype(zeros.dtype)),
        litter, {"histories": histories.state})
    matched = jnp.bincount(jnp.where(inventory.active, inventory.pft, n),
        length=n) == enabled.astype(jnp.int32)
    valid = (cohorts.valid & histories.valid & jnp.all(matched)
        & (site_area > .0001) & patch_state_valid(patch, n))
    live = (jnp.arange(patch_capacity) == 0) & valid

    def stack(value):
        mask = live.reshape((patch_capacity,) + (1,) * value.ndim)
        return jnp.where(mask, value, jnp.zeros_like(value))

    patches = jax.tree.map(stack, patch)
    topology = SourcePatchTopology(patch.identifier + integer(1), jnp.ones(1, dtype=bool),
        patch_numbers(patches), jnp.asarray(0.), jnp.asarray(1.))
    return ColdStartPatch(patches, topology, valid)


def organize_cold_start_canopy(cold, site_area, closure_threshold, geometry,
        woody, organize):
    """Apply the native site spread and canopy sequence before first optics.

    Producer signatures follow source_canopy_dynamics. The complete patch
    stocks and site spread publish together after successful organization.
    """
    from .source_canopy_dynamics import source_canopy_dynamics

    def update(state):
        proposal = source_canopy_dynamics(state.patches, state.topology.spread,
            site_area, closure_threshold, geometry, woody, organize)
        return ColdStartPatch(proposal.patches,
            state.topology._replace(spread=proposal.spread), proposal.valid)

    return jax.lax.cond(cold.valid, update, lambda state: state, cold)
