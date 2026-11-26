"""Atomic C12 recruitment/termination/fusion boundary from native EDMain."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .cohorts import insert_recruits
from .termination import terminate_cohorts
from .fusion import fuse_cohorts
from ..biogeochem.turnover import active_pools,carbon_total
from ..biogeochem.litter import litter_total


class CohortLifecycle(NamedTuple):
    inventory: object
    seeds: object
    litter: object
    insertion: object
    level_one: object
    fusion: object
    level_two: object
    carbon_residual: object
    valid: object


def cohort_lifecycle(initial,seeds,litter,recruitment,recruit_height,recruit_canopy_layer,
        pft_leaf_to_root,patch_area,geometry,litter_mapping,*,size_tolerance,age_tolerance,
        max_cohorts,nclmax,age_tracking=True,max_fusion_passes=256,recruit_extra=None,
        extra_fusion=None):
    """Insert/sort -> level 1 -> fuse/sort -> level 2, with one late commit.

    This is one patch's C12 boundary after source count decline and seed
    integration. litter_mapping(inventory) must return (roots,tissue_parameters)
    for that exact inventory, including recruits and post-fusion ordering.
    Explicit callbacks preserve topology-dependent root and PFT parameter
    mapping. Any later failure restores initial cohorts, pre-withdrawal seeds
    and fragmenting litter together. Patch disturbance, canopy organization,
    level-3 termination and subsequent environmental feedback follow separately.
    """
    if seeds.viable.ndim!=2 or seeds.viable.shape[0]!=1:
        raise ValueError('single-patch seed boundary required')
    pfts=recruitment.number.size
    insertion=insert_recruits(initial,seeds,recruitment,recruit_height,recruit_canopy_layer,
        pft_leaf_to_root,patch_area,extra=recruit_extra)
    roots,tissue=litter_mapping(insertion.inventory)
    first=terminate_cohorts(insertion.inventory,litter,roots,tissue,patch_area,
        level=1,nclmax=nclmax,pft_capacity=pfts)
    fusion=fuse_cohorts(first.inventory,geometry,size_tolerance=size_tolerance,
        age_tolerance=age_tolerance,max_cohorts=max_cohorts,pft_capacity=pfts,
        age_tracking=age_tracking,max_passes=max_fusion_passes,extra_fusion=extra_fusion)
    roots,tissue=litter_mapping(fusion.inventory)
    second=terminate_cohorts(fusion.inventory,first.litter,roots,tissue,patch_area,
        level=2,nclmax=nclmax,pft_capacity=pfts)
    def plant(s):
        return jnp.sum(carbon_total(active_pools(s.plants.carbon,s.active))*jnp.where(s.active,s.number,0.))
    seed=lambda s:jnp.sum(s.viable+s.germinated)
    area=jnp.where(patch_area>0.,patch_area,1.)
    residual=(plant(second.inventory)-plant(initial))/area+seed(insertion.seeds)-seed(seeds)+litter_total(second.litter)-litter_total(litter)
    valid=(insertion.valid&first.valid&fusion.valid&second.valid&jnp.isfinite(residual)
        &(jnp.abs(residual)<1e-10))
    select=lambda a,b:jax.tree.map(lambda x,y:jnp.where(valid,x,y),a,b)
    return CohortLifecycle(select(second.inventory,initial),select(insertion.seeds,seeds),
        select(second.litter,litter),insertion,first,fusion,second,residual,valid)
