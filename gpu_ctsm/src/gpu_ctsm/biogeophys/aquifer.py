"""Deep unconfined aquifer recharge/yield/baseflow with explicit accounting."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import AquiferState


class AquiferParameters(NamedTuple):
    porosity: jax.Array
    saturated_suction: jax.Array  # mm
    exponent: jax.Array
    minimum_specific_yield: jax.Array
    maximum_baseflow: jax.Array  # mm/s
    baseflow_decay: jax.Array  # 1/m
    soil_bottom: jax.Array  # m; water table must remain deeper than this


class AquiferStep(NamedTuple):
    state: AquiferState
    baseflow: jax.Array
    specific_yield: jax.Array
    water_residual: jax.Array
    energy_residual: jax.Array
    limited_baseflow: jax.Array
    valid: jax.Array


def specific_yield(depth,porosity,saturated_suction,exponent,minimum):
    """Local SoilHydrology analytical CH aquifer yield (below soil column)."""
    return jnp.maximum(minimum,porosity*(1.-(1.+1000.*depth/saturated_suction)**(-1./exponent)))


def aquifer_step(state,recharge,recharge_temperature,timestep,params: AquiferParameters,*,ice_impedance=1.):
    """Source below-column recharge/baseflow branch, plus bounded storage/heat.

    Recharge is signed mm/s; negative values represent capillary supply to the
    soil and leave at aquifer T. Positive recharge enters at supplied T. Yield
    is evaluated before each depth update as in the source. No within-soil
    water-table redistribution or pressure-driven capillary closure is included.
    Baseflow is storage-limited explicitly; an unfunded negative recharge or a
    rising water table entering the soil invalidates the entire proposal.
    """
    p=params;cp=4188.;reference=273.15
    yield_old=specific_yield(state.water_table_depth,p.porosity,p.saturated_suction,p.exponent,p.minimum_specific_yield)
    mass=state.water+recharge*timestep
    depth=state.water_table_depth-recharge*timestep/(1000.*yield_old)
    incoming_t=jnp.where(recharge>=0.,recharge_temperature,state.temperature)
    old_heat=cp*state.water*(state.temperature-reference)
    heat=old_heat+cp*recharge*timestep*(incoming_t-reference)
    mixed=reference+heat/(cp*jnp.where(mass>0.,mass,1.))
    mixed=jnp.where(mass>0.,mixed,state.temperature)
    sy=specific_yield(depth,p.porosity,p.saturated_suction,p.exponent,p.minimum_specific_yield)
    requested=ice_impedance*p.maximum_baseflow*jnp.exp(-p.baseflow_decay*depth)
    baseflow=jnp.minimum(requested,jnp.maximum(mass,0.)/timestep)
    water=jnp.where(requested>=mass/timestep,0.,mass-requested*timestep)
    depth=depth+baseflow*timestep/(1000.*sy)
    final_heat=cp*water*(mixed-reference)
    budget=water-state.water-timestep*(recharge-baseflow)
    energy=final_heat-old_heat-cp*timestep*(recharge*(incoming_t-reference)-baseflow*(mixed-reference))
    valid=(jnp.isfinite(state.water)&(state.water>=0.)&jnp.isfinite(recharge)&jnp.isfinite(timestep)&(timestep>0.)
        &jnp.isfinite(state.temperature)&(state.temperature>=reference)&jnp.isfinite(recharge_temperature)&(recharge_temperature>=reference)
        &jnp.isfinite(state.water_table_depth)&(state.water_table_depth>=p.soil_bottom)&(mass>=0.)
        &jnp.isfinite(depth)&(depth>=p.soil_bottom)&(state.water_table_depth-recharge*timestep/(1000.*yield_old)>=p.soil_bottom)
        &jnp.isfinite(mixed)&(mixed>=reference)&(mixed<373.15)
        &jnp.isfinite(ice_impedance)&(ice_impedance>=0.)&(ice_impedance<=1.)
        &jnp.isfinite(p.porosity)&(p.porosity>0.)&(p.porosity<1.)
        &jnp.isfinite(p.minimum_specific_yield)&(p.minimum_specific_yield>0.)&(p.minimum_specific_yield<=p.porosity))
    for v in (p.saturated_suction,p.exponent,p.soil_bottom):valid &= jnp.isfinite(v)&(v>0.)
    for v in (p.maximum_baseflow,p.baseflow_decay):valid &= jnp.isfinite(v)&(v>=0.)
    valid &= jnp.isfinite(budget)&(jnp.abs(budget)<1e-10)&jnp.isfinite(energy)&(jnp.abs(energy)<1e-6)
    return AquiferStep(AquiferState(water,depth,mixed),baseflow,sy,budget,energy,requested-baseflow,valid)
