"""Carbon-only maintenance turnover and source leaf-age transport."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.carbon import CohortCarbonPools


def carbon_total(pools):
    return jnp.sum(pools.leaf,axis=-1)+sum(pools[1:])


def active_pools(pools,active):
    m=jnp.asarray(active,bool)
    return CohortCarbonPools(jnp.where(m[...,None],pools.leaf,0.),*(jnp.where(m,x,0.) for x in pools[1:]))


def pools_valid(pools):
    valid=jnp.all(jnp.isfinite(pools.leaf)&(pools.leaf>=0.),axis=-1)
    for x in pools[1:]:valid &= jnp.isfinite(x)&(x>=0.)
    return valid


class TurnoverParameters(NamedTuple):
    branch_lifetime: jax.Array  # years; zero disables branch/storage turnover
    root_lifetime: jax.Array
    leaf_lifetime: jax.Array  # trailing physical leaf-age axis
    understory_leaf_lifetime: jax.Array
    drought_lifetime_factor: jax.Array


class MaintenanceTurnover(NamedTuple):
    pools: CohortCarbonPools
    litter: CohortCarbonPools  # external carbon export, same axes/units
    residual: jax.Array
    valid: jax.Array


def maintenance_turnover(pools,parameters,canopy_layer,evergreen,is_drought,*,active=True):
    """PRTLossFluxesMod carbon12 branch: no carbon retranslocation.

    Called once per day. Only the oldest leaf age turns over; other organs
    use their source lifetimes. Fractions above one are NOT clipped: invalid
    negative-pool proposals must not be committed. Source years_per_day=1/365.
    """
    m=jnp.asarray(active,bool);p=active_pools(pools,m)
    if jnp.ndim(p.leaf)<1 or p.leaf.shape[-1]<1:raise ValueError('physical leaf-age axis required')
    branch=jnp.where(m,parameters.branch_lifetime,0.);root=jnp.where(m,parameters.root_lifetime,0.)
    lon=jnp.where(jnp.asarray(canopy_layer)[...,None]==1,parameters.leaf_lifetime,parameters.understory_leaf_lifetime)
    lon=jnp.where(m[...,None],lon,1.)
    if lon.shape[-1]!=p.leaf.shape[-1]:raise ValueError('leaf lifetimes and physical age slots disagree')
    oldest=lon[...,-1]
    drought=jnp.asarray(is_drought)&m
    factor=jnp.where(drought,parameters.drought_lifetime_factor,1.)
    use_leaf=(oldest>1e-30)&jnp.asarray(evergreen)&m
    leaf_rate=jnp.where(use_leaf,1./(365.*jnp.where(use_leaf,oldest*factor,1.)),0.)
    br=jnp.where(branch>1e-30,1./(365.*jnp.where(branch>1e-30,branch,1.)),0.)
    rr=jnp.where(root>1e-30,1./(365.*jnp.where(root>1e-30,root,1.)),0.)
    last=jax.nn.one_hot(p.leaf.shape[-1]-1,p.leaf.shape[-1])
    litter=CohortCarbonPools(p.leaf*leaf_rate[...,None]*last,p.fine_root*rr,
        p.sapwood*br,p.structural*br,p.storage*br,jnp.zeros_like(p.reproduction))
    new=CohortCarbonPools(*(a-b for a,b in zip(p,litter)))
    residual=carbon_total(new)+carbon_total(litter)-carbon_total(p)
    valid=(pools_valid(p)&pools_valid(new)&pools_valid(litter)
        &jnp.isfinite(branch)&(branch>=0.)&jnp.isfinite(root)&(root>=0.)
        &jnp.all(jnp.isfinite(lon)&(lon>=0.),axis=-1)
        &jnp.where(use_leaf,jnp.isfinite(factor)&(factor>0.),True)
        &jnp.where(m,jnp.isfinite(canopy_layer)&(canopy_layer>=1)&(canopy_layer==jnp.floor(canopy_layer)),True)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return MaintenanceTurnover(new,litter,residual,valid)


class LeafAging(NamedTuple):
    pools: CohortCarbonPools
    net_allocation: jax.Array  # per age bin, sums to zero
    valid: jax.Array


def age_leaves(pools,parameters,canopy_layer,*,period_seconds=86400.,active=True):
    """PRTGenericMod:AgeLeaves; use a snapshot, so transfers never cascade.

    Preserve the source gate on CANOPY lifetime even in the understory. An
    enabled canopy gate with zero selected understory lifetime is invalid.
    All trailing slots represent physical age classes of this static group.
    """
    m=jnp.asarray(active,bool);p=active_pools(pools,m)
    canopy=jnp.where(m[...,None],parameters.leaf_lifetime,1.)
    selected=jnp.where(jnp.asarray(canopy_layer)[...,None]==1,canopy,parameters.understory_leaf_lifetime)
    selected=jnp.where(m[...,None],selected,1.)
    if selected.shape[-1]!=p.leaf.shape[-1]:raise ValueError('leaf lifetimes and physical age slots disagree')
    gate=(canopy[...,:-1]>1e-30)&m[...,None]
    rate=jnp.where(gate,period_seconds/(86400.*365.*jnp.where(gate,selected[...,:-1],1.)),0.)
    outgoing=p.leaf[...,:-1]*rate
    net=jnp.pad(outgoing,[(0,0)]*(outgoing.ndim-1)+[(1,0)])-jnp.pad(outgoing,[(0,0)]*(outgoing.ndim-1)+[(0,1)])
    new=p._replace(leaf=p.leaf+net)
    valid=(pools_valid(p)&pools_valid(new)&jnp.isfinite(period_seconds)&(period_seconds>0.)
        &jnp.all(jnp.isfinite(canopy)&(canopy>=0.)&jnp.isfinite(selected)&(selected>=0.),axis=-1)
        &jnp.all(~gate|(selected[...,:-1]>0.),axis=-1)
        &jnp.where(m,jnp.isfinite(canopy_layer)&(canopy_layer>=1)&(canopy_layer==jnp.floor(canopy_layer)),True)
        &jnp.all(jnp.isfinite(net),axis=-1)&(jnp.abs(jnp.sum(net,axis=-1))<1e-10))
    return LeafAging(new,net,valid)
