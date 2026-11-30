"""Recharge, source table/baseflow staging and conservative surface return."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.soil import SoilState
from ..state.hydrology import AquiferState
from ..biogeophys.recharge import groundwater_recharge,advance_water_table,GroundwaterRecharge,WaterTableRecharge
from ..biogeophys.saturated_baseflow import saturated_baseflow,topographic_baseflow,SaturatedBaseflow
from ..biogeophys.saturation import redistribute_saturation
from ..biogeophys.soil_water import matric_suction
from ..biogeophys.phase_change import enthalpy,decode_enthalpy


class GroundwaterParameters(NamedTuple):
    slope_degrees: jax.Array
    decay_depth: jax.Array  # m, source hkdepth
    minimum_specific_yield: jax.Array
    aquifer_water_baseline: jax.Array  # mm, explicit configuration
    ice_exponent: jax.Array = 6.


class GroundwaterStep(NamedTuple):
    state: AquiferState
    soil: SoilState
    baseflow: jax.Array
    enthalpy_flux: jax.Array  # W/m2, baseflow only
    surface_water: jax.Array  # mm, after baseflow storage transfer
    surface_enthalpy: jax.Array  # J/m2
    water_residual: jax.Array
    energy_residual: jax.Array
    valid: jax.Array
    recharge: GroundwaterRecharge
    table: WaterTableRecharge
    drainage: SaturatedBaseflow | None  # None only in a deferred, unfinished physical proposal
    pre_drainage: object = None  # GroundwaterPreDrainage; held through post-drainage selection


class GroundwaterPreDrainage(NamedTuple):
    soil: SoilState
    aquifer: AquiferState
    recharge: GroundwaterRecharge
    table: WaterTableRecharge
    bottom_flux: jax.Array
    incoming_energy: jax.Array
    old_aquifer_energy: jax.Array
    old_aquifer_water: jax.Array
    valid: jax.Array


def groundwater_step(grid,old_soil,advanced_soil,water,aquifer,hydraulics,
                     dry_capacity,timestep,parameters,*,phase_model=None):
    """Advance groundwater after the moisture-form water-table flow boundary.

    Input water is the raw Richards proposal; advanced_soil has undergone
    column excess routing/heat/phase. Interface flow at the column bottom
    transfers mass/heat between soil and deep aquifer. Within-soil recharge
    diagnoses table movement without duplicating that water in aquifer storage.
    Source table-boundary updates are retained, including the unresolved
    table-position recharge diagnostic. Acceptance additionally requires the
    complete physical water and heat balances; diagnostic recharge is never
    treated as a second water source or a discarded physical flux.
    """
    prepared=groundwater_pre_drainage(grid,old_soil,advanced_soil,water,aquifer,
        hydraulics,timestep,parameters)
    return groundwater_drainage(grid,prepared,hydraulics,dry_capacity,timestep,
        parameters,phase_model=phase_model)


def groundwater_pre_drainage(grid,old_soil,advanced_soil,water,aquifer,
                            hydraulics,timestep,parameters):
    """Recharge/table update before BGC; no baseflow or drainage redistribution.

    Mirrors the selected WaterTable-before-Drainage boundary. The returned
    soil is the advanced moisture/heat proposal, not the old record state.
    The full host still has snow/surface work before its reaction boundary.
    """
    p=parameters;dt=jnp.asarray(timestep)
    ice=old_soil.ice/(917.*grid.thickness*hydraulics.porosity)
    interface_ice=jnp.concatenate((.5*(ice[...,:-1]+ice[...,1:]),ice[...,-1:]),axis=-1)
    impedance=10.**(-jnp.asarray(p.ice_exponent)[...,None]*interface_ice)
    recharge=groundwater_recharge(grid,hydraulics,water.liquid/(1000.*grid.thickness),
        matric_suction(water.liquid,grid,hydraulics),impedance,aquifer.water_table_depth,dt,
        below_soil_recharge=water.interface_flux[...,-1])
    table=advance_water_table(grid,hydraulics,aquifer.water_table_depth,recharge.rate,dt,p.minimum_specific_yield,source_boundaries=True)
    bottom=water.interface_flux[...,-1]
    incoming_t=jnp.where(bottom>=0.,old_soil.temperature[...,-1],aquifer.temperature)
    old_aq_energy=4188.*aquifer.water*(aquifer.temperature-273.15)
    incoming_energy=4188.*bottom*dt*(incoming_t-273.15)
    mass=aquifer.water+table.aquifer_water_change
    aq_energy=old_aq_energy+incoming_energy
    mixed=jnp.where(mass>0.,273.15+aq_energy/(4188.*jnp.where(mass>0.,mass,1.)),aquifer.temperature)
    charged=AquiferState(mass,table.depth,mixed)
    valid=(water.valid&recharge.valid&table.valid
        &jnp.isfinite(aquifer.water)&(aquifer.water>=0.)
        &jnp.isfinite(aquifer.temperature)&(aquifer.temperature>=273.15)
        &jnp.isfinite(mixed)&(mixed>=273.15)&(mass>=0.))
    return GroundwaterPreDrainage(advanced_soil,charged,recharge,table,bottom,
        incoming_energy,old_aq_energy,aquifer.water,valid)


def groundwater_drainage(grid,prepared,hydraulics,dry_capacity,timestep,
                         parameters,*,phase_model=None):
    """Drain a prepared proposal once, after the pre-drainage BGC boundary."""
    p=parameters;dt=jnp.asarray(timestep)
    advanced_soil=prepared.soil;charged=prepared.aquifer
    recharge=prepared.recharge;table=prepared.table;bottom=prepared.bottom_flux
    incoming_energy=prepared.incoming_energy;old_aq_energy=prepared.old_aquifer_energy
    rate,rate_valid=topographic_baseflow(grid,table.depth,
        advanced_soil.ice/(917.*grid.thickness*hydraulics.porosity),
        p.slope_degrees,p.decay_depth,p.ice_exponent)
    drained=saturated_baseflow(grid,advanced_soil,charged,hydraulics,rate,dt,
        p.minimum_specific_yield,p.aquifer_water_baseline,dry_capacity)
    routed=redistribute_saturation(drained.soil.liquid,drained.soil.ice,
        enthalpy(*drained.soil,dry_capacity),
        1000.*grid.thickness*hydraulics.porosity-1000./917.*drained.soil.ice,dry_capacity)
    if phase_model in (None, 'source_ordered'):
        temperature=273.15+(routed.enthalpy+333700.*drained.soil.ice)/(dry_capacity+4188.*routed.liquid+2117.27*drained.soil.ice)
        soil=SoilState(temperature,routed.liquid,drained.soil.ice)
        if phase_model == 'source_ordered':
            # Drainage advects liquid enthalpy after the source thermal step.
            phase_valid = jnp.all(jnp.isfinite(temperature) & (temperature >= 180.)
                                  & (temperature <= 350.), axis=-1)
        else:
            phase_valid=jnp.all((temperature>=273.15)&(soil.ice==0.),axis=-1)
    else:
        phase=decode_enthalpy(routed.liquid+drained.soil.ice,routed.enthalpy,dry_capacity,
            model=phase_model,porosity=hydraulics.porosity,thickness=grid.thickness,
            saturated_suction=hydraulics.saturated_suction,exponent=hydraulics.exponent)
        soil=SoilState(phase.temperature,phase.liquid,phase.ice)
        phase_valid=jnp.all(phase.valid,axis=-1)
    pore_valid=jnp.all(soil.liquid/1000.+soil.ice/917.<=grid.thickness*hydraulics.porosity+1e-12,axis=-1)
    water_residual=(jnp.sum(soil.liquid+soil.ice-advanced_soil.liquid-advanced_soil.ice,axis=-1)
        +drained.aquifer.water-prepared.old_aquifer_water-dt*(bottom-rate)+routed.surface_water)
    energy_residual=(jnp.sum(enthalpy(*soil,dry_capacity)-enthalpy(*advanced_soil,dry_capacity),axis=-1)
        +4188.*drained.aquifer.water*(drained.aquifer.temperature-273.15)-old_aq_energy
        -incoming_energy+dt*drained.enthalpy_flux+routed.surface_enthalpy)
    valid=(prepared.valid&rate_valid&drained.valid&routed.valid&phase_valid&pore_valid
        &jnp.isfinite(water_residual)&(jnp.abs(water_residual)<1e-8)
        &jnp.isfinite(energy_residual)&(jnp.abs(energy_residual)<1e-5))
    return GroundwaterStep(drained.aquifer,soil,rate,drained.enthalpy_flux,
        routed.surface_water,routed.surface_enthalpy,water_residual,energy_residual,valid,
        recharge,table,drained,prepared)
