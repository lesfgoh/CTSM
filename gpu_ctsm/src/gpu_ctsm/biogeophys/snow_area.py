"""Covered-area snow advance with column-area storage and flux outputs."""
import jax.numpy as jnp
from ..state.hydrology import SnowLayers
from .snow import snow_step
from .snow_layers import layered_snow_step


def covered_snow_step(state,fraction,rain,snow,air_temperature,soil_temperature,
                      surface_heat,timestep,*,sublimation=0.,target_layer_depth=.05,**options):
    """Advance over snow-covered area, preserving column water and enthalpy.

    State water/enthalpy/depth are per COLUMN area. Divide all three by the
    covered fraction before the physical snow solve. Rain is spatially uniform;
    all snowfall enters the diagnosed snow-covered area. Heat and vapor fluxes
    are supplied per column area. Returned snow diagnostics/fluxes are per
    column area; temperature is intensive. Uncovered rain joins drainage with
    an explicit sensible-heat mixture. Fractions are held during this step.
    """
    f=jnp.asarray(fraction)
    layered=isinstance(state,SnowLayers)
    area=f[...,None] if layered else f
    safe=jnp.where(area>0.,area,1.)
    local=type(state)(*(v/safe for v in state))
    divisor=jnp.where(f>0.,f,1.)
    rain_local=jnp.where(f>0.,rain,0.)
    snow_local=jnp.where(f>0.,snow/divisor,0.)
    heat_local=jnp.where(f>0.,surface_heat/divisor,0.)
    vapor_local=jnp.where(f>0.,sublimation/divisor,0.)
    function=layered_snow_step if layered else snow_step
    if layered:
        options=dict(options,target_layer_depth=target_layer_depth)
        if options.get('layer_heat') is not None:
            options['layer_heat']=jnp.where((f>0.)[...,None],jnp.asarray(options['layer_heat'])/divisor[...,None],0.)
    out=function(local,rain_local,snow_local,air_temperature,soil_temperature,
        heat_local,timestep,sublimation=vapor_local,**options)
    column_state=type(state)(*(v*area for v in out.state))
    drainage=f*out.drainage+(1.-f)*rain
    heat=f*out.drainage*(out.drainage_temperature-273.15)+(1.-f)*rain*(air_temperature-273.15)
    drainage_temperature=jnp.where(drainage>0.,273.15+heat/jnp.where(drainage>0.,drainage,1.),jnp.maximum(air_temperature,273.15))
    initial_mass=jnp.sum(state.water,axis=-1) if layered else state.water
    valid=(out.valid&jnp.isfinite(f)&(f>=0.)&(f<=1.)
        &((f>0.)|((initial_mass==0.)&(snow==0.)&(surface_heat==0.)&(sublimation==0.)))
        &((f==0.)|((initial_mass+snow*timestep)>0.)|((rain>0.)&(air_temperature<273.15))))
    if layered:out=out._replace(refreeze_rate=out.refreeze_rate*f[...,None])
    return out._replace(state=column_state,ice=f*out.ice,liquid=f*out.liquid,
        drainage=drainage,drainage_temperature=drainage_temperature,
        ground_heat=f*out.ground_heat,water_residual=f*out.water_residual,
        energy_residual=f*out.energy_residual,vapor_enthalpy=f*out.vapor_enthalpy,valid=valid)
