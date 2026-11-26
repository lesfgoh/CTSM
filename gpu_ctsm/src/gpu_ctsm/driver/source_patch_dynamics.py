"""Source-order patch spawning, fusion and termination for treefall days."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..demography.patch_area import patch_numbers
from ..demography.patch_spawning import spawn_treefall
from ..demography.patch_termination import terminate_patches
from ..demography.patch_traversal import fuse_patches


class SourcePatchDynamics(NamedTuple):
    patches: object
    next_identifier: object
    landuse_allowed: object
    patch_numbers: object
    resize_error: object
    spawning: object
    fusion: object
    termination: object
    valid: object


def source_treefall_patch_dynamics(initial, disturbance, landuse_rates, create_patch,
        transfer, cleanup, cohort_fusion, *, pft_capacity, site_area,
        next_identifier, driver_landuse, landuse_allowed, min_landuse_fraction,
        maxpatches_by_landuse, profile_tolerance, nocomp=False, patch_extra=None,
        max_fusion_passes=256, max_termination_steps=None):
    """Run the patch portion of EDMain with a single commit.

    Input patches have completed recruitment and cohort cleanup. Disturbance
    arrays carry the pre-growth rates in patch order. Enabled fire, logging
    or land-use-transition demand requires the corresponding spawning mode.
    Litter export and the later canopy update consume the accepted patches.
    """
    if disturbance.shape != (initial.active.size, 4):
        raise ValueError('expected four disturbance rates per patch')
    if landuse_rates.shape != (initial.active.size, len(maxpatches_by_landuse)):
        raise ValueError('expected complete patch by land-use transition rates')

    active = initial.active[:, None]
    treefall_only = (jnp.all(jnp.where(active, disturbance[:, 1:] == 0., True))
                     & jnp.all(jnp.where(active, landuse_rates == 0., True)))
    spawned = spawn_treefall(
        initial, jnp.where(treefall_only, disturbance[:, 0], 0.),
        create_patch, transfer, cleanup, pft_capacity=pft_capacity,
        n_landuse=len(maxpatches_by_landuse), site_area=site_area,
        next_identifier=next_identifier, nocomp=nocomp)
    fused = fuse_patches(
        spawned.patches, cohort_fusion, pft_capacity=pft_capacity,
        maxpatches_by_landuse=maxpatches_by_landuse, profile_tolerance=profile_tolerance,
        site_area=site_area, nocomp=nocomp, patch_extra=patch_extra,
        max_passes=max_fusion_passes)
    terminated = terminate_patches(
        fused.patches, driver_landuse, landuse_allowed, min_landuse_fraction,
        site_area, pft_capacity=pft_capacity, nocomp=nocomp,
        patch_extra=patch_extra, max_steps=max_termination_steps)
    valid = treefall_only & spawned.valid & fused.valid & terminated.valid
    selected = jax.tree.map(lambda new, old: jnp.where(valid, new, old),
                            terminated.patches, initial)
    return SourcePatchDynamics(
        selected, jnp.where(valid, spawned.next_identifier, next_identifier),
        jnp.where(valid, terminated.landuse_allowed, landuse_allowed),
        jnp.where(valid, terminated.patch_number, patch_numbers(initial)),
        jnp.where(valid, spawned.resize_error + terminated.resize_error, 0.),
        spawned, fused, terminated, valid)


def remap_patch_vegetation_memory(memory, initial, structure, final):
    """Move host stores with the area traced through patch splits and merges."""
    spawned = structure.spawning
    intermediate = spawned.patches
    retained = (intermediate.identifier[:, None] == initial.identifier[None, :]) & (
        intermediate.active[:, None] & initial.active[None, :])
    contribution = jnp.where(retained, intermediate.area[:, None], 0.)
    created = spawned.donated_area > 0.
    new_id = spawned.next_identifier - spawned.groups_created + jnp.cumsum(created) - 1
    recipient = (intermediate.identifier[:, None] == new_id[None, :]) & (
        intermediate.active[:, None] & created[None, :])
    donor = (spawned.donor_trace[..., None] == initial.identifier[None, None, :]) & initial.active
    group_area = jnp.sum(jnp.where(donor, spawned.donor_area_trace[..., None], 0.), axis=1)
    contribution = contribution + recipient.astype(contribution.dtype) @ group_area

    def merge(areas, pair):
        donor_id, recipient_id = pair
        source = jnp.argmax(intermediate.active & (intermediate.identifier == donor_id))
        target = jnp.argmax(intermediate.active & (intermediate.identifier == recipient_id))
        moved = jnp.where(donor_id >= 0, areas[source], 0.)
        return areas.at[source].add(-moved).at[target].add(moved), None

    for journal in (structure.fusion.merge_trace, structure.termination.merge_trace):
        contribution, _ = jax.lax.scan(merge, contribution, journal)
    order = (final.identifier[:, None] == intermediate.identifier[None, :]) & (
        final.active[:, None] & intermediate.active[None, :])
    contribution = order.astype(contribution.dtype) @ contribution
    before = jnp.where(initial.active, initial.area, 0.)
    after = jnp.where(final.active, final.area, 0.)
    tolerance = 1e-10 * jnp.maximum(1., jnp.sum(before))
    valid = (jnp.all(jnp.abs(contribution.sum(axis=0) - before) <= tolerance)
             & jnp.all(jnp.abs(contribution.sum(axis=1) - after) <= tolerance))
    weight = contribution / jnp.where(final.active, after, 1.)[:, None]

    def move(values, inactive=0.):
        keep = initial.active.reshape((-1,) + (1,) * (values.ndim - 1))
        occupied = final.active.reshape(keep.shape)
        return jnp.where(occupied, weight @ jnp.where(keep, values, 0.), inactive)

    water = jax.tree.map(move, memory.canopy_water)
    for old, new in zip(memory.canopy_water, water):
        valid &= jnp.all(jnp.isfinite(new) & (new >= 0.))
        valid &= jnp.abs(after @ new - before @ jnp.where(initial.active, old, 0.)) < 1e-9
    active = final.active[:, None] & final.cohorts.active
    memory = memory._replace(canopy_water=water,
        conductance=jnp.where(active, final.cohorts.memory.conductance, 0.),
        snow_cover=move(memory.snow_cover),
        temperature=None if memory.temperature is None else move(memory.temperature, 288.15),
        pft_water_stress=None if memory.pft_water_stress is None else move(memory.pft_water_stress))
    return memory, valid, weight


def publish_source_patch_dynamics(site, result, *, litter_export=None, canopy_update=None):
    """Attach the structural result to the candidate for record-level commit."""
    from .source_record_runner import SourceDynamicsCandidate
    from ..state.environment import SourcePatchTopology

    if site.demography is None or site.patch_topology is None:
        raise ValueError('initialize demographic inventory and patch topology')
    topology = SourcePatchTopology(result.next_identifier, result.landuse_allowed,
                                  result.patch_numbers,
                                  site.patch_topology.resize_error + result.resize_error,
                                  site.patch_topology.spread)
    candidate = site._replace(demography=result.patches, patch_topology=topology)
    valid = result.valid
    if litter_export is not None:
        boundary = litter_export(result.patches)
        candidate = candidate._replace(soil_litter_flux=boundary.flux)
        valid = valid & boundary.valid
    if canopy_update is not None:
        if topology.spread is None:
            raise ValueError('initialize site spread before canopy dynamics')
        canopy = canopy_update(result.patches, topology.spread)
        candidate = candidate._replace(demography=canopy.patches,
            patch_topology=topology._replace(spread=canopy.spread))
        valid = valid & canopy.valid
    memory = getattr(site.land, 'auxiliary', None)
    transfer = None
    if getattr(memory, 'canopy_water', None) is not None:
        memory, coherent, transfer = remap_patch_vegetation_memory(memory, site.demography,
                                                                  result, candidate.demography)
        candidate = candidate._replace(land=candidate.land._replace(auxiliary=memory))
        valid &= coherent
    return SourceDynamicsCandidate(candidate, valid, transfer)


class DailyPatchProposal(NamedTuple):
    patch: object
    disturbance: object
    landuse_rates: object
    valid: object


def advance_source_demographic_day(site, prepared, phenology, advance_patch,
        restructure, litter_export, canopy_update):
    """Daily record producer for a patch inventory with explicit site traits.

    phenology is the completed site-day proposal. advance_patch receives the
    source slot index and a prepared record with that patch’s carbon window.
    It uses the prepared record and phenology with each patch's accepted state, returning
    the post-recruitment patch and pre-growth disturbance rates in that slot.
    restructure consumes all patches and rates without changing their initial
    association. The outer record still owns optics and final acceptance.
    """
    from .source_record_runner import SourceDynamicsCandidate
    from .source_carbon_phase import patch_carbon_window

    topology = site.patch_topology
    if site.demography is None or topology is None:
        raise ValueError('initialize demographic inventory and patch topology')
    n_landuse = topology.landuse_allowed.size
    shape = site.demography.cohorts.number.shape
    carbon_shape = prepared.carbon.daily.gross.shape
    patch_first = carbon_shape == shape
    if not patch_first and not (shape[0] == 1 and carbon_shape == shape[1:]):
        raise ValueError('daily carbon window must match patch and cohort capacities')

    def advance(item):
        slot, patch = item

        def inactive(p):
            return DailyPatchProposal(p, jnp.zeros(4, p.area.dtype),
                jnp.zeros(n_landuse, p.area.dtype), jnp.array(True))

        def active(p):
            window = patch_carbon_window(prepared.carbon, slot) if patch_first else prepared.carbon
            return advance_patch(slot, p, prepared._replace(carbon=window), phenology)

        return jax.lax.cond(patch.active, active, inactive, patch)

    slots = jnp.arange(site.demography.active.size, dtype=jnp.int32)
    daily = jax.lax.map(advance, (slots, site.demography))
    structure = restructure(daily.patch, daily.disturbance, daily.landuse_rates, topology)
    published = publish_source_patch_dynamics(
        site._replace(land=prepared.interval.state, phenology=phenology.state),
        structure, litter_export=litter_export, canopy_update=canopy_update)
    valid = (prepared.valid & prepared.carbon.due & phenology.valid
             & jnp.all(daily.valid) & published.valid)
    selected = jax.tree.map(lambda new, old: jnp.where(valid, new, old),
                            published.site, site)
    return SourceDynamicsCandidate(selected, valid, published.patch_transfer)
