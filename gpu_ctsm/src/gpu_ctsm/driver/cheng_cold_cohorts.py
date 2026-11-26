"""Competitive, carbon-only FATES cold cohorts from EDInitMod%init_cohorts."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..biogeochem.allometry import diameter_from_height
from ..biogeochem.growth import growth_targets
from ..demography.cohorts import (
    CohortInventory, cohort_inventory_valid, empty_cohort_inventory,
)
from ..state.carbon import CohortCarbonPools, CohortPlantState
from ..state.phenology import CohortPhenologyState
from .source_disturbance import initialize_source_cohort_memory


class ColdStartCohorts(NamedTuple):
    inventory: CohortInventory
    valid: jax.Array


def cold_start_cohorts(patch_area, enabled, density, minimum_height, allometry, *,
        capacity, leaf_age_capacity, uptake_layers, height_mode, leaf_mode,
        wood_mode, sapwood_mode=1, root_mode=1, storage_mode=1):
    """Initialize one cohort per enabled PFT for the selected native branch.

    Density is individuals per square meter. Tissue elongation comes from
    the caller's initialized site phenology. Patch canopy organization and
    hydraulic state are separate from cohort creation.
    """
    enabled = jnp.asarray(enabled, dtype=bool)
    density, minimum_height = jnp.asarray(density), jnp.asarray(minimum_height)
    if enabled.ndim != 1 or not enabled.size or (
            density.shape != enabled.shape or minimum_height.shape != enabled.shape):
        raise ValueError("matching nonempty PFT vectors required")
    if jnp.ndim(patch_area):
        raise ValueError("scalar patch area required")

    n = enabled.size
    initial = empty_cohort_inventory(capacity, leaf_age_capacity, uptake_layers,
        extra=initialize_source_cohort_memory(capacity))
    # EDInitMod uses minimum height, unit trim and no crown damage, and
    # initializes all leaf carbon in the first PARTEH age bin.
    diameter = diameter_from_height(minimum_height, allometry.height,
        mode=height_mode, active=enabled)
    parameters = allometry._replace(canopy_trim=1., crown_reduction=0.)
    targets = growth_targets(diameter.value, parameters, height_mode=height_mode,
        leaf_mode=leaf_mode, wood_mode=wood_mode, sapwood_mode=sapwood_mode,
        root_mode=root_mode, storage_mode=storage_mode, active=enabled)
    leaf, root, sapwood, storage, structure = targets.mass.T

    # Ascending PFT insertion places an equal-height newcomer before its peers.
    order = jnp.argsort(jnp.where(enabled, -minimum_height, jnp.inf)[::-1], stable=True)
    order = jnp.pad(n - 1 - order, (0, max(0, capacity - n)), constant_values=n)[:capacity]
    index = jnp.minimum(order, n - 1)
    active = (order < n) & enabled[index]

    def pack(value):
        return jnp.where(active, jnp.broadcast_to(value, (n,))[index], 0.)

    leaf_mass = initial.plants.carbon.leaf.at[:, 0].set(pack(leaf))
    pools = CohortCarbonPools(leaf_mass, pack(root), pack(sapwood),
        pack(structure), pack(storage), initial.plants.carbon.reproduction)
    elongation = pack(parameters.leaf_elongation)
    status = jnp.where(active, jnp.where(elongation > 0., 2, 1), 0)
    phenology = CohortPhenologyState(status, elongation,
        pack(parameters.root_elongation), pack(parameters.stem_elongation))
    # The port stores leaf/root; native allom_l2fr is root/leaf.
    ratio = jnp.asarray(parameters.root_to_leaf)
    leaf_to_root = 1. / jnp.where(ratio > 0., ratio, 1.)
    inventory = initial._replace(
        plants=CohortPlantState(pack(diameter.value), pools, phenology),
        number=pack(density * patch_area), height=pack(minimum_height),
        pft=jnp.where(active, index, -1).astype(initial.pft.dtype),
        canopy_layer=active.astype(initial.canopy_layer.dtype),
        canopy_trim=active.astype(initial.canopy_trim.dtype),
        crown_damage=active.astype(initial.crown_damage.dtype),
        leaf_to_root_ratio=pack(leaf_to_root), active=active, isnew=active,
        memory=initial.memory._replace(year_net_uptake=jnp.where(
            active[:, None], 999., initial.memory.year_net_uptake)))
    valid = (jnp.isfinite(patch_area) & (patch_area > 0.)
        & jnp.all(jnp.where(enabled, jnp.isfinite(ratio) & (ratio > 0.), True))
        & (jnp.sum(enabled) <= capacity) & jnp.all(diameter.valid & targets.valid)
        & cohort_inventory_valid(inventory, n))
    return ColdStartCohorts(jax.tree.map(
        lambda new, empty: jnp.where(valid, new, empty), inventory, initial), valid)
