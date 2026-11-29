"""Source infiltration capacity plus explicit conservative liquid pond routing."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SurfaceWater
from .phase_change import decode_enthalpy,enthalpy


def topmodel_saturated_fraction(fmax, fover, water_table, perched_table, frost_table):
    """CTSM ComputeFsatTopmodel, with positive depths measured in metres."""
    use_perched = (frost_table > perched_table) & (frost_table <= water_table)
    depth = jnp.where(use_perched, perched_table, water_table)
    return fmax * jnp.exp(-0.5 * fover * depth)


def infiltration_capacity(saturated_conductivity,ice_fraction,saturated_fraction,ice_exponent):
    """ComputeQinmaxHksat: min of first three ice-impeded Ksat, mm/s.

    Return whole-column capacity and valid flag. Surface-water area partition
    and water-table saturated fraction remain explicit host inputs.
    """
    k,ice=jnp.broadcast_arrays(saturated_conductivity,ice_fraction)
    if k.shape[-1]<3:raise ValueError('source infiltration capacity requires at least three layers')
    capacity=(1.-saturated_fraction)*jnp.min(10.**(-jnp.asarray(ice_exponent)[...,None]*ice[...,:3])*k[...,:3],axis=-1)
    valid=(jnp.all(jnp.isfinite(k)&(k>=0.)&jnp.isfinite(ice)&(ice>=0.)&(ice<=1.),axis=-1)
        &jnp.isfinite(saturated_fraction)&(saturated_fraction>=0.)&(saturated_fraction<=1.)
        &jnp.isfinite(ice_exponent)&(ice_exponent>=0.))
    return capacity,valid


class SurfaceRouting(NamedTuple):
    state: SurfaceWater
    infiltration: jax.Array
    runoff: jax.Array
    evaporation: jax.Array
    water_temperature: jax.Array
    water_residual: jax.Array
    energy_residual: jax.Array  # J/m2, includes liquid sensible-enthalpy transport
    valid: jax.Array
    frozen_water: jax.Array = 0.  # mm exported to snow
    frozen_enthalpy: jax.Array = 0.  # J/m2 exported to snow
    runoff_enthalpy: jax.Array = 0.  # W/m2 relative to liquid at freezing


def route_surface_water(state,incoming,incoming_temperature,capacity,timestep,
                         maximum_ponding,*,evaporation=0.,heat_flux=0.,evaporation_temperature=None,freeze=False,
                         saturated_runoff_fraction=None):
    """Finite liquid depression bucket; not the host microtopographic area model.

    Mix inputs, account for signed evaporation/dew, infiltrate up to explicit
    capacity, retain maximum_ponding mm, route excess to runoff. This bounded
    routing is a chosen conservation baseline, distinct from the source's
    percolation-area/runoff-time-constant scheme. Heat flux is nonlatent W/m2;
    evaporation latent heat must already be subtracted by the caller.
    freeze=True partitions enthalpy before infiltration and exports frozen
    mass/enthalpy for the caller to add to snow. Only liquid infiltrates.
    Physical ice heat capacity is used for fully frozen exports.
    A supplied saturated runoff fraction bypasses the pond with the incoming
    water temperature. Capacity already represents the unsaturated area.
    """
    cp=4188.;reference=273.15
    if saturated_runoff_fraction is None:
        bypass = 0.
        bypass_valid = True
    else:
        fraction = jnp.asarray(saturated_runoff_fraction)
        bypass = incoming * fraction
        bypass_valid = jnp.isfinite(fraction) & (fraction >= 0.) & (fraction <= 1.)
    pond_input = incoming - bypass
    supplied=state.water+timestep*pond_input
    energy=state.enthalpy+timestep*(cp*pond_input*(incoming_temperature-reference)+heat_flux)
    mixed=reference+energy/(cp*jnp.where(supplied>0.,supplied,1.))
    # Dew arrives at supplied incoming temperature; evaporation leaves at mixed T.
    requested=jnp.asarray(evaporation)
    evap=jnp.minimum(jnp.maximum(requested,0.),supplied/timestep)+jnp.minimum(requested,0.)
    e_temp=jnp.where(evap>=0.,mixed,incoming_temperature)
    if evaporation_temperature is not None:e_temp=jnp.asarray(evaporation_temperature)
    energy=energy-timestep*cp*evap*(e_temp-reference)
    available=jnp.where(requested>=supplied/timestep,0.,supplied-timestep*evap)
    mixed=reference+energy/(cp*jnp.where(available>0.,available,1.))
    frozen=jnp.zeros_like(available);frozen_energy=jnp.zeros_like(energy)
    phase_valid=True
    if freeze:
        phase=decode_enthalpy(available,energy)
        frozen=phase.ice
        frozen_energy=enthalpy(phase.temperature,0.,frozen)
        energy=energy-frozen_energy
        available=phase.liquid
        mixed=phase.temperature
        phase_valid=phase.valid
    infiltration=jnp.minimum(capacity,available/timestep)
    # Select exact empty/full stores at the active bounds. Reconstructing a
    # drained store as mass - dt*(mass/dt) leaves signed roundoff under XLA.
    remainder=jnp.where(capacity>=available/timestep,0.,available-timestep*capacity)
    final=jnp.minimum(remainder,maximum_ponding)
    pond_runoff = (remainder - final) / timestep
    runoff = pond_runoff + bypass
    bypass_enthalpy = cp * bypass * (incoming_temperature - reference)
    runoff_enthalpy = cp * pond_runoff * (mixed - reference) + bypass_enthalpy
    final_energy=cp*final*(mixed-reference)
    water_budget=final-state.water-timestep*(incoming-evap-infiltration-runoff)+frozen
    energy_budget=final_energy-state.enthalpy-timestep*(cp*incoming*(incoming_temperature-reference)+heat_flux
        -cp*evap*(e_temp-reference)-cp*(infiltration+pond_runoff)*(mixed-reference)-bypass_enthalpy)+frozen_energy
    # No liquid store can absorb a heat flux once dry: return invalid instead
    # of discarding orphan energy or silently freezing surface water.
    valid=(bypass_valid&phase_valid&jnp.isfinite(timestep)&(timestep>0.)&jnp.isfinite(maximum_ponding)&(maximum_ponding>=0.)
        &jnp.isfinite(capacity)&(capacity>=0.)&jnp.isfinite(incoming)&(incoming>=0.)
        &jnp.isfinite(state.water)&(state.water>=0.)&jnp.isfinite(state.enthalpy)
        &jnp.isfinite(requested)&jnp.isfinite(heat_flux)&jnp.isfinite(incoming_temperature)&(incoming_temperature>=(180. if freeze else reference))
        &jnp.isfinite(mixed)&((mixed>=reference)|((available==0.)&freeze))&(mixed<373.15)&(jnp.abs(evap-requested)<1e-12)
        &jnp.isfinite(water_budget)&(jnp.abs(water_budget)<1e-10)&(jnp.abs(energy_budget)<1e-6)
        &((available>0.) | (jnp.abs(energy)<1e-8)))
    return SurfaceRouting(SurfaceWater(final,final_energy),infiltration,runoff,evap,mixed,water_budget,energy_budget,valid,frozen,frozen_energy,runoff_enthalpy)
