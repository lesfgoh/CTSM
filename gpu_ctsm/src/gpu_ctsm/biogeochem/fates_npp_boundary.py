"""PARTEH net-organ receipts and source instantaneous patch NPP export."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.carbon import CohortCarbonPools
from .turnover import carbon_total


class NetAllocationReceipt(NamedTuple):
    value: CohortCarbonPools  # signed kgC/individual/day; leaf age axis retained
    residual: jax.Array
    valid: jax.Array


def net_allocation_from_carbon_stage(stage):
    """Selected C12 stage: phenology transfer + aging + allocation transport.

    Turnover and herbivory are losses, not net allocation. C12 maintenance
    retranslocation is zero in this selected source path. Diameter correction
    does not alter carbon pools. Do not replace this with final-minus-original
    whole-plant pools, which includes nonreactive losses.
    """
    zero=jax.tree.map(jnp.zeros_like,stage.state.carbon)
    phenology=zero if stage.phenology is None else stage.phenology.net_allocation
    aging=zero._replace(leaf=stage.aging.net_allocation)
    allocation=jax.tree.map(jnp.subtract,stage.state.carbon,stage.aging.pools)
    net=jax.tree.map(lambda p,a,b:p+a+b,phenology,aging,allocation)
    residual=carbon_total(net)+stage.pending_carbon-stage.budget.net
    finite=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in net]))
    valid=stage.valid&finite&jnp.isfinite(residual)&(jnp.abs(residual)<1e-10)
    return NetAllocationReceipt(net,residual,valid)


class FatesPatchNPP(NamedTuple):
    aboveground: jax.Array  # source annavg_agnpp_pa, gC/m2 patch/s
    belowground: jax.Array  # source annavg_bgnpp_pa, gC/m2 patch/s
    annual_sum: jax.Array  # source annsum_npp_pa, gC/m2 patch/year
    valid: jax.Array


def cold_patch_npp(patch_capacity):
    """Source export arrays are reset to zero before new cohorts are skipped."""
    z=jnp.zeros(patch_capacity,dtype=jnp.float64)
    return FatesPatchNPP(z,z,z,jnp.array(True))


def patch_npp_valid(boundary):
    if boundary.aboveground.ndim!=1 or boundary.aboveground.shape!=boundary.belowground.shape or boundary.aboveground.shape!=boundary.annual_sum.shape:
        raise ValueError('complete patch NPP capacities required')
    expected=(boundary.belowground+boundary.aboveground)*365.*86400.
    return (boundary.valid&jnp.all(jnp.isfinite(boundary.aboveground)&jnp.isfinite(boundary.belowground)
        &jnp.isfinite(boundary.annual_sum)&(jnp.abs(boundary.annual_sum-expected)<1e-10*(1.+jnp.abs(expected)))))


def fates_patch_npp(net_allocation,cohort_number,patch_index,patch_area,aboveground_fraction,isnew,*,
                    bare=False,active=True):
    """Original FatesSoilBGCFluxMod export, no time averaging despite names.

    Explicit cohorts in source traversal order; patch areas in m2 and counts
    in individuals. Net allocation may be negative. New and bare-patch cohorts
    are excluded; no NPP/climatology is invented for empty patches.
    """
    net=net_allocation;number=jnp.asarray(cohort_number);index=jnp.asarray(patch_index)
    areas=jnp.asarray(patch_area);n=number.size
    if number.ndim!=1 or index.shape!=(n,) or areas.ndim!=1 or areas.size<1 or net.leaf.shape[:-1]!=(n,):
        raise ValueError('explicit cohort/leaf-age and complete patch mappings required')
    if any(jnp.shape(x)!=(n,) for x in net[1:]):raise ValueError('per-cohort net organ allocation required')
    safe=jnp.clip(index.astype(jnp.int32),0,areas.size-1)
    enabled=jnp.broadcast_to(jnp.asarray(active,bool),(n,))
    bare=jnp.broadcast_to(jnp.asarray(bare,bool),areas.shape)
    use=enabled&~jnp.asarray(isnew,bool)&~bare[safe]
    vals=CohortCarbonPools(jnp.where(use[:,None],net.leaf,0.),*(jnp.where(use,x,0.) for x in net[1:]))
    agb=jnp.where(use,aboveground_fraction,0.)
    factor=jnp.where(use,number,0.)/jnp.where(areas[safe]>0.,areas[safe],1.)*1000.
    shared=vals.sapwood+vals.storage+vals.structural
    above=factor*(jnp.sum(vals.leaf,axis=-1)+vals.reproduction+agb*shared)/86400.
    below=factor*(vals.fine_root+(1.-agb)*shared)/86400.
    def add(carry,row):
        ag,bg=carry;i,a,b=row
        return (ag.at[i].add(a),bg.at[i].add(b)),None
    (ag,bg),_=jax.lax.scan(add,(jnp.zeros_like(areas,dtype=above.dtype),jnp.zeros_like(areas,dtype=below.dtype)),(safe,above,below))
    valid=(jnp.all(jnp.isfinite(areas)&(areas>0.))
        &jnp.all(jnp.where(enabled,(index>=0)&(index<areas.size)&(index==jnp.floor(index)),True))
        &jnp.all(jnp.where(use,jnp.isfinite(number)&(number>=0.)&jnp.isfinite(agb)&(agb>=0.)&(agb<=1.),True))
        &jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in vals]))
        &jnp.all(jnp.isfinite(ag)&jnp.isfinite(bg)))
    return FatesPatchNPP(ag,bg,(bg+ag)*365.*86400.,valid)


def demographic_patch_npp(patches, aboveground_fraction):
    """Export carried net allocation in current patch slots and source order."""
    cohorts = patches.cohorts
    shape = cohorts.number.shape
    if jnp.shape(aboveground_fraction) != shape:
        raise ValueError('one aboveground fraction per demographic cohort required')
    slots = jnp.broadcast_to(jnp.arange(shape[0])[:, None], shape)
    bare = ~patches.active | (patches.nocomp_label == 0)
    active = patches.active[:, None] & cohorts.active

    def ordered(x):
        return x[::-1].reshape((cohorts.number.size,) + x.shape[2:])

    return fates_patch_npp(
        jax.tree.map(ordered, cohorts.memory.net_allocation), ordered(cohorts.number),
        ordered(slots), jnp.where(patches.active, patches.area, 1.),
        ordered(aboveground_fraction), ordered(cohorts.isnew), bare=bare,
        active=ordered(active))
