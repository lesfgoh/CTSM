"""Carbon-only FatesGrazing/PRTHerbivoryLosses and explicit loss receipts."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .turnover import active_pools,pools_valid,carbon_total


class GrazingInputs(NamedTuple):
    rate: jax.Array  # land-use grazing rate, fraction/day
    palatability: jax.Array
    height: jax.Array  # m; current source height
    crown_depth: jax.Array  # m; source CrownDepth result
    maximum_height: jax.Array  # m; grazer reach
    lai: jax.Array  # current treelai, not an area-weighted patch LAI
    is_cropland: jax.Array
    woody: jax.Array
    carbon_use_efficiency: jax.Array  # consumed carbon returned to litter


class Herbivory(NamedTuple):
    pools: object
    fraction: jax.Array
    by_age: jax.Array  # incremental consumed mass, kgC/individual
    consumed: jax.Array
    litter: jax.Array
    atmosphere: jax.Array
    residual: jax.Array
    valid: jax.Array


def graze(pools,inputs,net_primary_production,*,active=True):
    """Once-per-day source leaf grazing, before maintenance turnover.

    Nonpositive NPP disables grazing for ALL land uses in the pinned code.
    Cropland additionally requires LAI >= .25. Woody exposure uses the
    supplied source CrownDepth; it is evaluated only for enabled grazers.
    No retranslocation or mass-fraction clipping is introduced. Excess loss
    produces an invalid negative-pool proposal, never a repaired state.
    Litter/atmosphere receipts are per individual; patch density and chemical
    litter partition belong to the downstream host, not this pool kernel.
    """
    m=jnp.asarray(active,bool);p=active_pools(pools,m);x=inputs
    rate=jnp.where(m,x.rate,0.);pal=jnp.where(m,x.palatability,0.)
    npp=jnp.where(m,net_primary_production,0.);lai=jnp.where(m,x.lai,0.)
    effective=rate*pal
    enabled=m&(effective>0.)&(npp>0.)&(~jnp.asarray(x.is_cropland)|(lai>=.25))
    use_crown=enabled&jnp.asarray(x.woody)
    height=jnp.where(use_crown,x.height,1.);depth=jnp.where(use_crown,x.crown_depth,1.)
    reach=jnp.where(use_crown,x.maximum_height,1.)
    safe_depth=jnp.where(depth>0.,depth,1.)
    exposure=jnp.clip((reach-(height-depth))/safe_depth,0.,1.)
    fraction=jnp.where(enabled,effective*jnp.where(use_crown,exposure,1.),0.)
    loss=p.leaf*fraction[...,None]
    new=p._replace(leaf=p.leaf-loss)
    consumed=jnp.sum(loss,axis=-1)
    efficiency=jnp.where(m,x.carbon_use_efficiency,0.)
    litter=consumed*efficiency;atmosphere=consumed*(1.-efficiency)
    residual=carbon_total(new)+litter+atmosphere-carbon_total(p)
    valid=(pools_valid(p)&pools_valid(new)&jnp.isfinite(rate)&(rate>=0.)
        &jnp.isfinite(pal)&(pal>=0.)&jnp.isfinite(npp)&jnp.isfinite(lai)&(lai>=0.)
        &jnp.isfinite(efficiency)&(efficiency>=0.)&(efficiency<=1.)
        &jnp.where(use_crown,jnp.isfinite(height)&jnp.isfinite(depth)&jnp.isfinite(reach)
            &(height>0.)&(depth>0.)&(depth<=height)&(reach>=0.),True)
        &jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.)
        &jnp.all(jnp.isfinite(loss)&(loss>=0.),axis=-1)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return Herbivory(new,fraction,loss,consumed,litter,atmosphere,residual,valid)
