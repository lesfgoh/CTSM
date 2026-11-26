"""One bulk snow layer: source fresh density/conductivity and conserved phase.

Vapor exchange and optional compaction are supported; use snow_layers for
layered heat and split/merge. Grain/radiative aging and SNICAR remain separate.
Surface energy and soil temperature are explicit inputs.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SnowState
from .phase_change import decode_enthalpy,enthalpy,FREEZING,LATENT_FUSION,CP_ICE,CP_WATER


def new_snow_density(temperature,wind=0.,*,cold_model='slater2017',wind_dependent=False,wind_scale=1.):
    """NewSnowBulkDensity source branches, kg/m3; wind_scale is explicit."""
    warm=50.+1.7*jnp.maximum(temperature-FREEZING+15.,0.)**1.5
    warm=jnp.where(temperature>FREEZING+2.,50.+1.7*17.**1.5,warm)
    if cold_model=='anderson1976':cold=jnp.full_like(jnp.asarray(temperature),50.,dtype=jnp.result_type(temperature,1.))
    elif cold_model=='slater2017':
        t=jnp.maximum(temperature-FREEZING,-57.55)
        cold=-(50./15.+.0333*15.)*t-.0333*t**2
    else:raise ValueError('unsupported cold fresh-snow density model')
    rho=jnp.where(temperature>FREEZING-15.,warm,cold)
    if wind_dependent:
        rho=rho+jnp.where(wind>.1,266.861*((1.+jnp.tanh(wind/wind_scale))/2.)**8.8,0.)
    return rho


def snow_conductivity(density):
    """SoilThermProp Jordan1991 bulk-snow conductivity, W/m/K."""
    return .023+(7.75e-5*density+1.105e-6*density**2)*(2.29-.023)


class SnowStep(NamedTuple):
    state: SnowState
    temperature: jax.Array
    ice: jax.Array
    liquid: jax.Array
    drainage: jax.Array  # mm/s to surface water
    drainage_temperature: jax.Array
    ground_heat: jax.Array  # W/m2, positive snow -> soil, includes empty-pack bypass
    water_residual: jax.Array
    energy_residual: jax.Array  # J/m2
    valid: jax.Array
    vapor_enthalpy: jax.Array = 0.  # W/m2, phase enthalpy transported with vapor


def snow_step(state,rain,snow,air_temperature,soil_temperature,surface_heat,timestep,*,
               wind=0.,liquid_holding_fraction=.03,cold_density_model='slater2017',
               minimum_conduction_depth=.01,sublimation=0.,vapor_temperature=None,compaction=None):
    """Implicit basal conduction, analytic phase, retained liquid and drainage.

    Rain and snow rates are already throughfall/unloading. A dry empty pack
    passes rain and its temperature directly to the pond, and passes snow
    energy forcing to soil. Snowfall enters at min(air T, freezing). All ice
    and liquid mass and input sensible/latent energy are accounted for.
    """
    old=decode_enthalpy(state.water,state.enthalpy)
    snowfall=snow*timestep;rainfall=rain*timestep
    ice_temperature=jnp.minimum(air_temperature,FREEZING)
    input_heat=CP_WATER*rainfall*(air_temperature-FREEZING)+(CP_ICE*(ice_temperature-FREEZING)-LATENT_FUSION)*snowfall
    mass=state.water+rainfall+snowfall
    energy=state.enthalpy+input_heat
    from .snow_layers import vapor_exchange,compact_snow
    from ..state.hydrology import SnowLayers
    tv=old.temperature if vapor_temperature is None else vapor_temperature
    vapor_mass,vapor_energy,removed,supply=vapor_exchange(jnp.asarray(mass)[...,None],jnp.asarray(energy)[...,None],sublimation*timestep,tv)
    mass=vapor_mass[...,0];energy=vapor_energy[...,0]+timestep*surface_heat
    active=((state.water+snowfall)>0.)|((rain>0.)&(air_temperature<FREEZING))|(sublimation<0.)
    rho=new_snow_density(air_temperature,wind,cold_model=cold_density_model)
    depth=state.depth+snowfall/rho+jnp.maximum(-sublimation*timestep,0.)/rho
    depth=depth*jnp.minimum(1.,mass/jnp.where(state.water+snowfall+rainfall>0.,state.water+snowfall+rainfall,1.))
    ice_before=old.ice+snowfall
    density=mass/jnp.where(depth>0.,depth,1.)
    conductance=jnp.where(active,snow_conductivity(density)/jnp.maximum(.5*depth,minimum_conduction_depth),0.)
    # Analytic solution E_new + dt*G*(T(E_new)-Tsoil) = E_available.
    r=energy+timestep*conductance*(soil_temperature-FREEZING)
    cice=jnp.where(mass>0.,CP_ICE*mass,1.)
    cwater=jnp.where(mass>0.,CP_WATER*mass,1.)
    cold=(r-timestep*conductance*LATENT_FUSION*mass/cice)/(1.+timestep*conductance/cice)
    warm=r/(1.+timestep*conductance/cwater)
    solved=jnp.where(r < -LATENT_FUSION*mass,cold,jnp.where(r>0.,warm,r))
    phase=decode_enthalpy(mass,solved)
    basal=conductance*(phase.temperature-soil_temperature)
    holding=liquid_holding_fraction*phase.ice
    drained=jnp.maximum(0.,phase.liquid-holding)
    drain_t=phase.temperature
    after_mass=jnp.where(drained>=mass,0.,mass-drained)
    after_energy=jnp.where(after_mass>0.,solved-CP_WATER*drained*(drain_t-FREEZING),0.)
    rho_ice=jnp.where(ice_before>0.,ice_before/jnp.maximum(depth,1e-12),rho)
    after_depth=jnp.where(phase.ice>0.,phase.ice/rho_ice,0.)
    # Empty snow is a boundary, not a zero-capacity heat reservoir.
    after_mass=jnp.where(active,after_mass,state.water)
    after_energy=jnp.where(active,after_energy,state.enthalpy)
    after_depth=jnp.where(active,after_depth,state.depth)
    drainage=jnp.where(active,drained/timestep,rain)
    drain_t=jnp.where(active,drain_t,air_temperature)
    drain_t=jnp.where(drainage>0.,drain_t,FREEZING)
    ground_heat=jnp.where(active,basal,surface_heat)
    water_budget=after_mass-state.water-timestep*(rain+snow-sublimation-drainage)
    energy_budget=after_energy-state.enthalpy-input_heat+removed-timestep*(surface_heat-ground_heat)
    energy_budget=energy_budget+timestep*CP_WATER*drainage*(drain_t-FREEZING)
    remaining=decode_enthalpy(after_mass,after_energy)
    after_depth=jnp.maximum(after_depth,remaining.ice/917.+remaining.liquid/1000.)
    compact_valid=True
    if compaction is not None:
        compacted,compact_valid=compact_snow(SnowLayers(jnp.asarray(after_mass)[...,None],jnp.asarray(after_energy)[...,None],jnp.asarray(after_depth)[...,None]),timestep,compaction)
        after_depth=compacted.depth[...,0]
    valid=(old.valid&remaining.valid&supply&compact_valid&jnp.isfinite(sublimation)&jnp.isfinite(timestep)&(timestep>0.)
           &jnp.isfinite(state.depth)&(state.depth>=0.)&((old.ice<=0.)|(state.depth>0.))
           &(old.ice/917.+old.liquid/1000.<=state.depth+1e-12)
           &jnp.isfinite(rain)&(rain>=0.)&jnp.isfinite(snow)&(snow>=0.)
           &jnp.isfinite(air_temperature)&(air_temperature>=180.)&(air_temperature<=350.)
           &jnp.isfinite(soil_temperature)&(soil_temperature>=180.)&(soil_temperature<=350.)
           &jnp.isfinite(wind)&(wind>=0.)&jnp.isfinite(surface_heat)
           &jnp.isfinite(liquid_holding_fraction)&(liquid_holding_fraction>=0.)&(liquid_holding_fraction<1.)
           &jnp.isfinite(minimum_conduction_depth)&(minimum_conduction_depth>0.)
           &jnp.isfinite(water_budget)&(jnp.abs(water_budget)<1e-9)&jnp.isfinite(energy_budget)&(jnp.abs(energy_budget)<1e-5)
           &jnp.isfinite(drain_t)&(drain_t>=FREEZING-1e-10))
    return SnowStep(SnowState(after_mass,after_energy,after_depth),remaining.temperature,remaining.ice,remaining.liquid,
                    drainage,drain_t,ground_heat,water_budget,energy_budget,valid,removed/timestep)
