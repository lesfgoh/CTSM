"""Ordinary vegetation CTSM interception, capacity excess and snow unloading."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import CanopyWater


class InterceptionParameters(NamedTuple):
    liquid_storage_per_area: jax.Array  # mm / unit exposed LAI+SAI
    snow_storage_per_area: jax.Array
    interception_fraction: jax.Array
    snow_temperature_unload_timescale: jax.Array  # K s
    snow_wind_unload_factor: jax.Array
    maximum_wetted_fraction: jax.Array


class InterceptionResult(NamedTuple):
    state: CanopyWater
    rain_throughfall: jax.Array  # mm/s, includes capacity drip
    snow_throughfall: jax.Array  # mm/s, includes excess/unloading
    intercepted_rain: jax.Array
    intercepted_snow: jax.Array
    liquid_drip: jax.Array
    snow_unloading: jax.Array
    wet_fraction: jax.Array
    dry_fraction: jax.Array
    snow_cover_fraction: jax.Array
    water_residual: jax.Array  # mm
    valid: jax.Array


class CanopyWetFractions(NamedTuple):
    wet: jax.Array
    dry: jax.Array
    snow_cover: jax.Array
    valid: jax.Array


def canopy_wet_fractions(state,exposed_lai,exposed_sai,params,*,exposed=True,canopy_fraction=None,
                         previous_snow_cover=0.):
    """BulkDiag_FracWet, without advancing interception or unloading.

    Stores are local unless canopy_fraction is supplied, in which case they
    are column amounts and are converted once. Fractions are always local.
    Masked/unexposed stores may be NaN. Source unexposed wet/dry fractions are
    zero, while snow cover is left unchanged and must be supplied explicitly.
    """
    m=jnp.asarray(exposed,bool)
    liquid=jnp.where(m,state.liquid,0.);solid=jnp.where(m,state.snow,0.)
    lai=jnp.where(m,exposed_lai,0.);sai=jnp.where(m,exposed_sai,0.)
    area=lai+sai
    if canopy_fraction is None:f=jnp.ones_like(area)
    else:f=jnp.where(m,jnp.asarray(canopy_fraction),1.)
    liquid=liquid/jnp.where(f>0.,f,1.);solid=solid/jnp.where(f>0.,f,1.)
    positive=liquid+solid>0.
    safe_area=jnp.where(area>0.,area,1.)
    wet=jnp.where(m&positive,jnp.minimum(
        (jnp.where(positive,liquid+solid,1.)/(safe_area*params.liquid_storage_per_area))**.666666666666,
        params.maximum_wetted_fraction),0.)
    dry=jnp.where(m,(1.-wet)*lai/safe_area,0.)
    snow_active=jnp.where(solid>0.,jnp.minimum(
        (jnp.where(solid>0.,solid,1.)/(safe_area*params.snow_storage_per_area))**.15,1.),0.)
    snow=jnp.where(m,snow_active,jnp.asarray(previous_snow_cover))
    valid=jnp.ones_like(m,dtype=bool)
    for x in (liquid,solid,lai,sai):valid &= ~m|(jnp.isfinite(x)&(x>=0.))
    valid &= ~m|(jnp.isfinite(area)&(area>0.)&jnp.isfinite(f)&(f>0.)&(f<=1.))
    for x in (params.liquid_storage_per_area,params.snow_storage_per_area):
        valid &= jnp.isfinite(x)&(x>0.)
    maximum=params.maximum_wetted_fraction
    valid &= jnp.isfinite(maximum)&(maximum>=0.)&(maximum<=1.)
    valid &= m|(jnp.isfinite(snow)&(snow>=0.)&(snow<=1.))
    return CanopyWetFractions(wet,dry,snow,valid)


def intercept_precipitation(state,rain,snow,air_temperature,wind,exposed_lai,exposed_sai,
                             timestep,params: InterceptionParameters,*,model='clm5',exposed=True,canopy_fraction=None,
                             previous_snow_cover=0.):
    """Precipitation before canopy energy. Rates use kg/m2/s (mm/s).

    Capacity removal preserves the source's precipitation-triggered gate;
    temperature/wind unloading is computed after interception/excess. Wet
    diagnostics follow BulkDiag_FracWet. No irrigation, tracer, urban-wall or
    structural-change unloading branch is included. Phase exchange inside
    intercepted stores is left to canopy energy/phase processes. With
    canopy_fraction, LAI/SAI are local vegetation areas and stores/returned
    fluxes use column area; fractions remain local diagnostics.
    """
    if canopy_fraction is not None:
        f=jnp.asarray(canopy_fraction)
        safe=jnp.where(f>0.,f,1.)
        local=intercept_precipitation(CanopyWater(state.liquid/safe,state.snow/safe),rain,snow,
            air_temperature,wind,exposed_lai,exposed_sai,timestep,params,model=model,
            exposed=jnp.asarray(exposed) & (f > 0.),
            previous_snow_cover=previous_snow_cover)
        stores=CanopyWater(f*local.state.liquid,f*local.state.snow)
        # An opened patch has no interception capacity. Release inherited
        # water once, even when the first record after disturbance is dry.
        duration = jnp.where(timestep > 0., timestep, 1.)
        bare_drip = jnp.where(f == 0., state.liquid / duration, 0.)
        bare_unload = jnp.where(f == 0., state.snow / duration, 0.)
        through_rain=(1.-f)*rain+f*local.rain_throughfall+bare_drip
        through_snow=(1.-f)*snow+f*local.snow_throughfall+bare_unload
        residual=stores.liquid+stores.snow-state.liquid-state.snow-timestep*(rain+snow-through_rain-through_snow)
        bare_consistent = (f > 0.) | ((exposed_lai == 0.) & (exposed_sai == 0.))
        valid=(local.valid&bare_consistent&jnp.isfinite(f)&(f>=0.)&(f<=1.)
               &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
        return InterceptionResult(stores,through_rain,through_snow,f*local.intercepted_rain,
            f*local.intercepted_snow,f*local.liquid_drip+bare_drip,
            f*local.snow_unloading+bare_unload,local.wet_fraction,
            local.dry_fraction,local.snow_cover_fraction,residual,valid)
    area=exposed_lai+exposed_sai
    gate=jnp.asarray(exposed)&((rain+snow)>0.)
    if model=='clm5':fraction=params.interception_fraction*jnp.tanh(area)
    elif model=='clm4':fraction=.25*(1.-jnp.exp(-.5*area))
    else:raise ValueError('interception model must be clm4 or clm5')
    snow_fraction=1.-jnp.exp(-.5*area)
    intercepted_rain=jnp.where(gate,rain*fraction,0.)
    intercepted_snow=jnp.where(gate,snow*snow_fraction,0.)
    liquid=state.liquid+timestep*intercepted_rain
    solid=state.snow+timestep*intercepted_snow
    drip=jnp.where(gate,jnp.maximum(0.,liquid-params.liquid_storage_per_area*area)/timestep,0.)
    excess=jnp.where(gate,jnp.maximum(0.,solid-params.snow_storage_per_area*area)/timestep,0.)
    liquid=jnp.where(gate,jnp.minimum(liquid,params.liquid_storage_per_area*area),liquid)
    solid=jnp.where(gate,jnp.minimum(solid,params.snow_storage_per_area*area),solid)
    unload_temp=jnp.maximum(0.,solid*(air_temperature-270.15)/params.snow_temperature_unload_timescale)
    unload_wind=params.snow_wind_unload_factor*solid*wind/1.56e5
    unload=jnp.where(jnp.asarray(exposed)&(solid>0.),jnp.minimum(unload_temp+unload_wind,solid/timestep),0.)
    solid=jnp.where(unload>=solid/timestep,0.,solid-timestep*unload)
    through_rain=rain-intercepted_rain+drip
    through_snow=snow-intercepted_snow+excess+unload
    fractions=canopy_wet_fractions(CanopyWater(liquid,solid),exposed_lai,exposed_sai,params,exposed=exposed,
        previous_snow_cover=previous_snow_cover)
    wet,dry,cover=fractions[:3]
    budget=liquid+solid-state.liquid-state.snow-timestep*(rain+snow-through_rain-through_snow)
    valid=jnp.isfinite(timestep)&(timestep>0.)&jnp.isfinite(air_temperature)&(air_temperature>0.)
    for value in (state.liquid,state.snow,rain,snow,wind,exposed_lai,exposed_sai):
        valid &= jnp.isfinite(value)&(value>=0.)
    for value in (params.liquid_storage_per_area,params.snow_storage_per_area,params.snow_temperature_unload_timescale):
        valid &= jnp.isfinite(value)&(value>0.)
    for value in (params.interception_fraction,params.maximum_wetted_fraction):
        valid &= jnp.isfinite(value)&(value>=0.)&(value<=1.)
    valid &= (fractions.valid&jnp.isfinite(params.snow_wind_unload_factor)&(params.snow_wind_unload_factor>=0.)
              &(~jnp.asarray(exposed) | (area>0.))&jnp.isfinite(liquid)&(liquid>=0.)
              &jnp.isfinite(solid)&(solid>=0.)&jnp.isfinite(budget)&(jnp.abs(budget)<1e-10))
    return InterceptionResult(CanopyWater(liquid,solid),through_rain,through_snow,
        intercepted_rain,intercepted_snow,drip,excess+unload,wet,dry,cover,budget,valid)
