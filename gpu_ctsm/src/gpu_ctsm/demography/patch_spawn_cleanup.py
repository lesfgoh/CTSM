"""Atomic native post-spawning terminate1/fuse/terminate2 cohort consumer."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .termination import terminate_cohorts
from .patch_fusion import fuse_patch_cohorts,patch_state_valid
from ..biogeochem.turnover import active_pools,carbon_total
from ..biogeochem.litter import litter_total


class SpawnPatchCleanup(NamedTuple):
    patch: object
    level_one: object
    fusion: object
    level_two: object
    carbon_residual: object
    valid: object


def cleanup_spawn_patch(initial,geometry,litter_mapping,*,pft_capacity,nclmax,
        size_tolerance,age_tolerance,max_cohorts,age_tracking=True,max_fusion_passes=256,
        nocomp=False,extra_fusion=None):
    """Original cleanup for each donor and, after all donors, the new patch.

    Carry cached crown areas and yesterday layers through every deletion and
    actual fusion. litter_mapping(inventory) supplies roots/tissue parameters
    for the current reordered inventory. Any late failure restores all input
    patch fields, including pending fluxes, stocks, canopy and host memories.
    """
    def terminate(patch,level):
        roots,tissue=litter_mapping(patch.cohorts)
        receipt=terminate_cohorts(patch.cohorts,patch.litter.pools,roots,tissue,patch.area,
            level=level,nclmax=nclmax,pft_capacity=pft_capacity)
        index=jnp.maximum(receipt.source_index,0);m=receipt.inventory.active
        canopy=jax.tree.map(lambda x:jnp.where(m,x[index],0.),patch.canopy)
        return patch._replace(cohorts=receipt.inventory,canopy=canopy,
            litter=patch.litter._replace(pools=receipt.litter)),receipt
    first,one=terminate(initial,1)
    fusion=fuse_patch_cohorts(first,geometry,pft_capacity=pft_capacity,size_tolerance=size_tolerance,
        age_tolerance=age_tolerance,max_cohorts=max_cohorts,age_tracking=age_tracking,
        max_passes=max_fusion_passes,nocomp=nocomp,extra_fusion=extra_fusion)
    proposal,two=terminate(fusion.patch,2)
    def carbon(patch):
        s=patch.cohorts
        plants=jnp.sum(carbon_total(active_pools(s.plants.carbon,s.active))*jnp.where(s.active,s.number,0.))
        return plants+patch.area*(litter_total(patch.litter.pools)+jnp.sum(patch.litter.seeds.viable+patch.litter.seeds.germinated))
    residual=carbon(proposal)-carbon(initial)
    valid=(patch_state_valid(initial,pft_capacity,nocomp=nocomp)&one.valid&fusion.valid&two.valid
        &patch_state_valid(proposal,pft_capacity,nocomp=nocomp)&jnp.isfinite(residual)
        &(jnp.abs(residual)<=1e-11*jnp.maximum(1.,jnp.abs(carbon(initial)))))
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposal,initial)
    return SpawnPatchCleanup(selected,one,fusion,two,residual,valid)
