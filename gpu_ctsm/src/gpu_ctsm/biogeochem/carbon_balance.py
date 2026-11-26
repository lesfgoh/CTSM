"""Daily FATES GPP/maintenance accumulation and pre-allocation carbon budget."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.carbon import DailyCarbonState,CohortCarbonRates,CohortCarbonTotals


class CarbonAccumulation(NamedTuple):
    state: DailyCarbonState
    valid: jax.Array


def accumulate_carbon(state,rates,timestep,*,active=True,day_seconds=86400.):
    """Accumulate accepted rates once; do not call in energy/root iterations.

    Trailing cohort axes are explicit. timestep/elapsed/day_seconds must be
    broadcast onto them by the caller (e.g. dt[...,None] for batched patches).
    Crossing a daily boundary is invalid; the integration driver must split it.
    """
    m=jnp.asarray(active,bool)
    safe=CohortCarbonRates(*(jnp.where(m,x,0.) for x in rates))
    totals=CohortCarbonTotals(*(timestep*x for x in safe))
    out=accumulate_carbon_totals(state,totals,timestep,active=m,day_seconds=day_seconds)
    valid=out.valid
    for x in safe:valid &= jnp.isfinite(x)&(x>=0.)
    return CarbonAccumulation(out.state,valid)


def accumulate_carbon_totals(state,totals,elapsed,*,active=True,day_seconds=86400.):
    """Source _acc += _tstep; totals already integrate accepted substeps."""
    m=jnp.asarray(active,bool)
    old=DailyCarbonState(*(jnp.where(m,x,0.) for x in state))
    safe=CohortCarbonTotals(*(jnp.where(m,x,0.) for x in totals))
    valid=jnp.isfinite(elapsed)&(elapsed>0.)&jnp.isfinite(day_seconds)&(day_seconds>0.)
    for x in (*old,*safe):valid &= jnp.isfinite(x)&(x>=0.)
    time=old.elapsed+elapsed
    new=DailyCarbonState(*(jnp.where(m,a+b,0.) for a,b in zip(old[:3],safe)),jnp.where(m,time,0.))
    valid &= jnp.where(m,time<=day_seconds+1e-8,True)
    return CarbonAccumulation(new,valid)


class DailyCarbonBudget(NamedTuple):
    gross: jax.Array
    maintenance: jax.Array
    growth: jax.Array
    net: jax.Array  # kgC/individual/day, raw PARTEH input before grazing/turnover
    storage_required: jax.Array
    allocation_ready: jax.Array  # false when starvation/mortality handling is required
    residual: jax.Array
    valid: jax.Array


def daily_carbon_budget(state,growth_fraction,storage,*,active=True,day_seconds=86400.):
    """EDMainMod growth tax and NPP; retain negative net carbon without clipping.

    No pools are mutated. Source grazing/turnover/allometric allocation and
    mortality still follow this accounting stage. Buffers must span one day.
    """
    m=jnp.asarray(active,bool)
    g,r,f,s=jnp.broadcast_arrays(jnp.where(m,state.gross,0.),jnp.where(m,state.maintenance,0.),
        jnp.where(m,growth_fraction,0.),jnp.where(m,storage,0.))
    growth=f*jnp.maximum(g-r,0.)
    net=g-r-growth
    required=jnp.maximum(-net,0.)
    residual=g-r-growth-net
    valid=(jnp.isfinite(day_seconds)&(day_seconds>0.)&jnp.isfinite(g)&(g>=0.)&jnp.isfinite(r)&(r>=0.)
        &jnp.isfinite(f)&(f>=0.)&(f<=1.)&jnp.isfinite(s)&(s>=0.)
        &jnp.where(m,jnp.isfinite(state.elapsed)&(jnp.abs(state.elapsed-day_seconds)<1e-8),True)
        &jnp.where(m,jnp.isfinite(state.nitrogen_fixation)&(state.nitrogen_fixation>=0.),True)
        &jnp.isfinite(net)&jnp.isfinite(residual)&(jnp.abs(residual)<1e-12))
    return DailyCarbonBudget(g,r,growth,net,required,valid&(required<=s),residual,valid)

