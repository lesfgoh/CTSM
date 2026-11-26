"""Local host water-table equilibrium and perched/frost-table diagnostics.

These are source equation ports, not a saturated-zone mass redistribution
algorithm. They never overwrite prognostic soil/aquifer water stores.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .soil_hydraulics import hydraulics_valid


class WaterTableEquilibrium(NamedTuple):
    volume: jax.Array  # m3/m3, layer mean CH equilibrium water
    matric_potential: jax.Array  # mm, source zq with suction floor
    gap_volume: jax.Array  # mean between hydrologic bottom and a deeper table
    gap_potential: jax.Array
    valid: jax.Array


def water_table_equilibrium(grid,params,water_table_depth,*,minimum_suction=-1e8):
    """SoilWaterMovement equilibrium vol_eq/zq, including a straddled layer.

    Integrates CH retention over each unsaturated part, adds the saturated
    fraction, then recovers zq from layer-mean saturation. Requires b>1 as in
    the supported source soil regime. log/expm1 evaluate the same integral
    without subtracting nearly equal powers near layer/table interfaces.
    """
    poro,suction,b=jnp.broadcast_arrays(params.porosity,params.saturated_suction,params.exponent)
    depth=jnp.asarray(water_table_depth)[...,None]*1000.
    top=grid.interfaces[:-1]*1000.;bottom=grid.interfaces[1:]*1000.
    upper=jnp.maximum(depth-top,0.);lower=jnp.maximum(depth-bottom,0.)
    a=1.-1./b;safe_a=jnp.where(a>0.,a,1.)
    def integral(lo,hi,p,s,a):
        start=jnp.log1p(lo/s);end=jnp.log1p(hi/s)
        return p*s/a*jnp.exp(a*start)*jnp.expm1(a*(end-start))
    volume=(integral(lower,upper,poro,suction,safe_a)+poro*(bottom-top-upper+lower))/(bottom-top)
    volume=jnp.clip(volume,0.,poro)
    potential=jnp.maximum(minimum_suction,-suction*jnp.maximum(volume/poro,.01)**(-b))
    gap=jnp.maximum(jnp.asarray(water_table_depth)*1000.-bottom[-1],0.)
    gap_mean=integral(0.,gap,poro[...,-1],suction[...,-1],safe_a[...,-1])/jnp.where(gap>0.,gap,1.)
    gap_mean=jnp.where(gap>0.,jnp.clip(gap_mean,0.,poro[...,-1]),poro[...,-1])
    gap_potential=jnp.maximum(minimum_suction,-suction[...,-1]*jnp.maximum(gap_mean/poro[...,-1],.01)**(-b[...,-1]))
    valid=(grid.valid&hydraulics_valid(params)&jnp.isfinite(water_table_depth)&(water_table_depth>=0.)
        &jnp.all(b>1.,axis=-1)&jnp.all(jnp.isfinite(volume)&jnp.isfinite(potential),axis=-1)
        &jnp.isfinite(gap_mean)&jnp.isfinite(gap_potential)&jnp.isfinite(minimum_suction)&(minimum_suction<0.))
    return WaterTableEquilibrium(volume,potential,gap_mean,gap_potential,valid)


class PerchedWaterTable(NamedTuple):
    frost_depth: jax.Array  # m, source top of selected frozen layer
    perched_depth: jax.Array  # m; initialized to frost depth when absent
    frozen_layer: jax.Array  # zero-based source index (last layer if none)
    has_frost: jax.Array
    has_perched: jax.Array
    valid: jax.Array


class ThetaWaterTable(NamedTuple):
    depth: jax.Array
    unsaturated_layer: jax.Array  # zero based; first layer when none is found
    valid: jax.Array


def theta_water_table(grid,state,porosity,bedrock_index):
    """Pinned ThetaBasedWaterTable, including first-layer edge convention.

    The source sat_lev=0.9 is default real promoted to r8. The deepest layer
    at/below that threshold is selected, searching only above bedrock.
    Fully saturated profiles return the first LOWER interface, not zero.
    """
    liquid,ice,phi=jnp.broadcast_arrays(state.liquid,state.ice,porosity)
    n=liquid.shape[-1];bed=jnp.asarray(bedrock_index)
    threshold=0.8999999761581421
    saturation=(liquid/(1000.*grid.thickness)+ice/(917.*grid.thickness))/phi
    candidates=(jnp.arange(n)<bed[...,None])&(saturation<=threshold)
    k=jnp.max(jnp.where(candidates,jnp.arange(n),0),axis=-1)
    next_index=jnp.minimum(k+1,n-1)
    gather=lambda a,i:jnp.take_along_axis(a,i[...,None],axis=-1)[...,0]
    s1=gather(saturation,k);s2=gather(saturation,next_index)
    interpolate=(k>0)&(k<bed-1)
    delta=s2-s1
    slope=(grid.centers[next_index]-grid.centers[k])/jnp.where(interpolate,delta,1.)
    intercept=grid.centers[next_index]-slope*s2
    depth=jnp.where(k==0,grid.interfaces[1],jnp.where(interpolate,
        jnp.maximum(0.,slope*threshold+intercept),grid.interfaces[jnp.clip(bed.astype(jnp.int32),1,n)]))
    valid=(grid.valid&(bed>=1)&(bed<=n)&(bed==jnp.floor(bed))
        &jnp.all(jnp.isfinite(liquid)&(liquid>=0.)&jnp.isfinite(ice)&(ice>=0.)
            &jnp.isfinite(phi)&(phi>0.)&(phi<1.),axis=-1)
        &jnp.isfinite(depth)&(~interpolate|(delta!=0.)))
    return ThetaWaterTable(depth,k,valid)


def perched_water_table(grid,state,porosity,water_table_depth):
    """SoilHydrologyMod PerchedWaterTable ordinary-column branch, sat_lev=.9.

    Preserves source choices for warm columns and surface-frozen columns.
    Source interpolation is undefined for a fully saturated flat profile;
    return valid=False for that active branch rather than manufacture a depth.
    This is diagnostic: it removes no water and adds no perched drainage.
    """
    t,liquid,ice,poro=jnp.broadcast_arrays(state.temperature,state.liquid,state.ice,porosity)
    n=t.shape[-1];idx=jnp.arange(n)
    saturation=(liquid/(1000.*grid.thickness)+ice/(917.*grid.thickness))/poro
    transitions=(t[...,:-1]>273.15)&(t[...,1:]<=273.15)
    transition=jnp.min(jnp.where(transitions,jnp.arange(1,n),n),axis=-1,initial=n)
    fallback=jnp.where(t[...,0]>273.15,n-1,0)
    k=jnp.where(transition<n,transition,fallback)
    gather=lambda a,i:jnp.take_along_axis(a,i[...,None],axis=-1)[...,0]
    tk=gather(t,k);frost=grid.interfaces[k]
    frozen=tk<=273.15
    threshold=0.8999999761581421  # original default-real sat_lev=0.9 promoted to r8
    candidates=(idx<=k[...,None])&(saturation<=threshold)
    kp=jnp.max(jnp.where(candidates,idx,0),axis=-1)
    kp=jnp.where(frozen,kp,k)
    next_index=jnp.minimum(kp+1,n-1)
    s1=gather(saturation,kp);s2=gather(saturation,next_index)
    delta=s2-s1
    interpolate=(k>kp)&(k>0)&~((water_table_depth<frost)&frozen)
    depth=jnp.where(s1>s2,grid.interfaces[kp],
        jnp.maximum(0.,grid.centers[next_index]+(threshold-s2)*(grid.centers[next_index]-grid.centers[kp])/jnp.where(jnp.abs(delta)>1e-12,delta,1.)))
    perched=jnp.where(interpolate,depth,frost)
    valid=(grid.valid&jnp.isfinite(water_table_depth)&(water_table_depth>=0.)
        &jnp.all(jnp.isfinite(t)&jnp.isfinite(poro)&(poro>0.)&(poro<1.)&jnp.isfinite(liquid)&(liquid>=0.)
            &jnp.isfinite(ice)&(ice>=0.)&(saturation<=1.+1e-12),axis=-1)
        &jnp.isfinite(perched)&~(interpolate&(jnp.abs(delta)<=1e-12)))
    return PerchedWaterTable(frost,perched,k,frozen,frozen&(perched<frost),valid)
