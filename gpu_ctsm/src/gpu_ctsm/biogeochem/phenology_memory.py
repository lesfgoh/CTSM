"""Pinned FatesCumulativeMemoryMod daily histories and cold-start defaults."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.phenology import SitePhenologyState


def _ordered_sum(values):
    """Reference serial reduction; threshold decisions can depend on one ULP."""
    return jax.lax.fori_loop(0,values.shape[-1],lambda i,total:total+values[...,i],
        jnp.zeros(values.shape[:-1],dtype=values.dtype))


def _ordered_mean(values):
    # The barrier acts ONLY on a scalar constant, so it needs no tangent or
    # mapped rule. It prevents x/10 -> x*.1 changing threshold-side rounding.
    divisor=jax.lax.optimization_barrier(jnp.asarray(values.shape[-1],dtype=values.dtype))
    return _ordered_sum(values)/divisor


class SitePhenologyInitialization(NamedTuple):
    state: SitePhenologyState
    valid: jax.Array


def cold_site_phenology(pfts,start_day_of_year):
    """EDInitMod non-restart defaults; no unknown archived state is guessed.

    PFT count is static. Start day of year comes from the selected host
    calendar. This initializes phenology only, not soil/vegetation pools.
    """
    if pfts<1:raise ValueError('phenology needs at least one PFT')
    doy=jnp.asarray(start_day_of_year)
    if not jnp.issubdtype(doy.dtype,jnp.integer):raise ValueError('start day of year must be integer')
    batch=doy.shape
    integer=lambda value:jnp.full(batch,value,jnp.int32)
    pft_integer=lambda value:jnp.full(batch+(pfts,),value,jnp.int32)
    on=jnp.asarray(100-doy,jnp.int32);off=jnp.asarray(300-doy,jnp.int32)
    pft_on=jnp.broadcast_to(on[...,None],batch+(pfts,));pft_off=jnp.broadcast_to(off[...,None],batch+(pfts,))
    state=SitePhenologyState(integer(0),jnp.zeros(batch+(10,)),jnp.full(batch+(pfts,10),.5),
        jnp.zeros(batch+(pfts,10)),integer(0),jnp.full(batch,30.),integer(2),on,off,
        integer(0),integer(0),integer(0),pft_integer(2),pft_on,pft_off,pft_integer(0),pft_integer(0),
        jnp.ones(batch+(pfts,)))
    return SitePhenologyInitialization(state,(doy>=1)&(doy<=365))


class PhenologyMemoryUpdate(NamedTuple):
    state: SitePhenologyState
    temperature: jax.Array  # area-weighted daily canopy degC / first-patch fallback
    liquid: jax.Array  # (...,PFT), root-weighted below top soil layer
    suction: jax.Array
    root_scratch: jax.Array  # source scratch after fallback, NOT a replacement uptake profile
    used_second_layer_fallback: jax.Array
    valid: jax.Array


def update_phenology_memory(state,patch_temperature24,patch_canopy_area,soil_liquid_volume,
        soil_temperature,soil_suction,root_fraction,max_rooting_index):
    """Date -> thermal shift -> PFT moisture shift; a pure daily proposal.

    Inputs are source daily running-mean vegetation temperatures (K), current
    patch total-canopy areas, host soil liquid volume/temperature(K)/suction
    (mm), and already computed source PFT root profiles. Root index is one
    based; source uses at least TWO layers even if that index is one. Top
    layer is excluded. The fallback overwrites only the second-layer scratch
    root fraction and fixes its denominator to one, preserving other weights.

    Soil-temperature gate is strictly > 273.15-2 K and liquid > 0. Frozen/dry
    suction becomes -1e6 mm. Liquid-volume history still uses every selected
    root layer. No replacement root model or partially filled-history mean is
    introduced. Histories include the pinned cold defaults during startup.
    The host must commit this once per accepted full day with site phenology.
    """
    temp,area=jnp.broadcast_arrays(patch_temperature24,patch_canopy_area)
    liquid,tsoil,suction=jnp.broadcast_arrays(soil_liquid_volume,soil_temperature,soil_suction)
    roots=jnp.asarray(root_fraction);index=jnp.asarray(max_rooting_index)
    if not jnp.issubdtype(jnp.asarray(state.model_date).dtype,jnp.integer):raise ValueError('phenology date must be integer')
    if not jnp.issubdtype(index.dtype,jnp.integer):raise ValueError('rooting index must be integer')
    if temp.ndim<1 or temp.shape[-1]<1:raise ValueError('allocate a patch axis')
    if liquid.ndim<1 or liquid.shape[-1]<2:raise ValueError('source phenology requires at least two soil layers')
    if roots.ndim<2 or roots.shape[-1]!=liquid.shape[-1]:raise ValueError('root profile needs PFT/soil axes')
    pfts,nsoil=roots.shape[-2:]
    if state.temperature_memory.shape[-1:]!=(10,) or state.liquid_memory.shape[-2:]!=(pfts,10) or state.suction_memory.shape[-2:]!=(pfts,10):
        raise ValueError('source phenology requires ten-day histories and matching PFT capacity')
    batch=jnp.broadcast_shapes(jnp.shape(state.model_date),temp.shape[:-1],liquid.shape[:-1],
        roots.shape[:-2],index.shape,state.temperature_memory.shape[:-1],state.liquid_memory.shape[:-2],state.suction_memory.shape[:-2])
    temp,area=[jnp.broadcast_to(x,batch+(temp.shape[-1],)) for x in (temp,area)]
    liquid,tsoil,suction=[jnp.broadcast_to(x,batch+(nsoil,)) for x in (liquid,tsoil,suction)]
    roots=jnp.broadcast_to(roots,batch+(pfts,nsoil));index=jnp.broadcast_to(index,batch)
    weight=_ordered_sum(area);weighted=weight>1e-30
    used=weighted[...,None]&(area>0.)
    safe_temperature=jnp.where(used,temp,0.)
    mean=_ordered_sum(safe_temperature*area)/jnp.where(weighted,weight,1.)
    fallback=jnp.where(weighted,273.15,temp[...,0])
    temperature=jnp.where(weighted,mean,fallback)-273.15
    count=jnp.maximum(2,jnp.minimum(nsoil,index))
    layer=jnp.arange(nsoil)
    below=(layer>=1)&(layer<count[...,None])
    selected=below[...,None,:]
    safe_roots=jnp.where(selected,roots,0.)
    denominator=_ordered_sum(safe_roots)
    second=denominator<=1e-30
    scratch=roots.at[...,1].set(jnp.where(second,1.,roots[...,1]))
    safe_roots=jnp.where(selected,scratch,0.)
    denominator=jnp.where(second,1.,denominator)
    weights=safe_roots/denominator[...,None]
    needed=jnp.any((weights>0.)&selected,axis=-2)
    liq=jnp.where(needed,liquid,0.)
    warm=(liq>0.)&(jnp.where(liq>0.,tsoil,0.)>271.15)
    safe_suction=jnp.where(warm,suction,-1e6)
    # Source liquid divides AFTER summation; source suction divides each
    # layer's product BEFORE its ordered accumulation. Preserve both.
    root_liquid=_ordered_sum(safe_roots*liq[...,None,:])/denominator
    root_suction=_ordered_sum(safe_suction[...,None,:]*safe_roots/denominator[...,None])
    old_t=jnp.broadcast_to(state.temperature_memory,batch+(10,))
    old_l=jnp.broadcast_to(state.liquid_memory,batch+(pfts,10))
    old_s=jnp.broadcast_to(state.suction_memory,batch+(pfts,10))
    new=state._replace(model_date=jnp.broadcast_to(state.model_date,batch)+1,
        temperature_memory=jnp.concatenate((temperature[...,None],old_t[...,:-1]),axis=-1),
        liquid_memory=jnp.concatenate((root_liquid[...,None],old_l[...,:-1]),axis=-1),
        suction_memory=jnp.concatenate((root_suction[...,None],old_s[...,:-1]),axis=-1))
    valid=jnp.all(jnp.isfinite(area)&(area>=0.),axis=-1)&jnp.isfinite(weight)&\
        jnp.all(jnp.where(used,jnp.isfinite(temp)&(temp>0.),True),axis=-1)&\
        jnp.where(weighted,True,jnp.isfinite(fallback)&(fallback>0.))&\
        jnp.all(jnp.where(selected,jnp.isfinite(roots)&(roots>=0.),True),axis=(-2,-1))&\
        jnp.all(jnp.where(needed,jnp.isfinite(liquid)&(liquid>=0.)&(liquid<=1.),True),axis=-1)&\
        jnp.all(jnp.where(needed&(liq>0.),jnp.isfinite(tsoil)&(tsoil>0.),True),axis=-1)&\
        jnp.all(jnp.where(needed&warm,jnp.isfinite(suction)&(suction<=0.),True),axis=-1)&\
        jnp.all(jnp.isfinite(old_t)&(old_t> -273.15),axis=-1)&\
        jnp.all(jnp.isfinite(old_l)&(old_l>=0.)&(old_l<=1.),axis=(-2,-1))&\
        jnp.all(jnp.isfinite(old_s)&(old_s<=0.),axis=(-2,-1))&\
        (state.model_date>=0)&(index>=1)&jnp.isfinite(temperature)&\
        jnp.all(jnp.isfinite(root_liquid)&jnp.isfinite(root_suction),axis=-1)
    return PhenologyMemoryUpdate(new,temperature,root_liquid,root_suction,scratch,second,valid)
