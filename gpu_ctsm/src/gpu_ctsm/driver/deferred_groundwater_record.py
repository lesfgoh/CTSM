"""Adaptive physical prefix followed by one record-length groundwater drain.

The selected source order performs recharge/water-table preparation before
biogeochemistry and baseflow drainage after it.  This module stages that order
for a record whose physical substeps are chosen adaptively:

* every accepted substep holds the complete aquifer state, so physical trials
  are independent of the adaptive time grid;
* the signed soil/aquifer water exchange and the advected bottom heat are
  integrated explicitly in the prefix budgets (they are not discarded);
* at record completion the charged aquifer is rebuilt once from the accepted
  integrals, the actual accepted pre-drainage soil is supplied to the existing
  source groundwater drainage stage for the full source duration, and a
  single source receipt is issued.

The water-table position is reconstructed by applying the accepted integrated
recharge once to the held initial table.  That is the source record-boundary
update; serial within-record table motion is intentionally not applied because
the whole aquifer state is held across substeps.  Snow topology is outside this
snow-free adapter.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import AquiferState
from ..state.soil import SoilState
from ..biogeophys.recharge import GroundwaterRecharge,advance_water_table
from ..biogeophys.soil_domain import layer_count,hydrologic_grid,hydrologic_parameters
from .deferred_non_aquifer_record import SourceRecordReceipt
from .evolving_interval import IntervalProposal
from .finish_groundwater_land import finish_groundwater_land
from .groundwater import GroundwaterPreDrainage,GroundwaterStep
from .soil_gas_boundary import physical_surface_runoff
from .water_cycle import total_water


class DeferredGroundwaterRates(NamedTuple):
    surface_runoff: object  # mm/s, physical surface routes only
    runoff: object  # mm/s, all physical prefix runoff; deferred drainage excluded
    recharge: object  # mm/s, signed aquifer water change (source QCHARGE)
    table_recharge: object  # mm/s, signed water-table recharge used for depth
    exchange_heat: object  # W/m2, advected heat into the held aquifer
    vegetation: object = None  # optional outer vegetation/snow/SW rate tree


class DeferredGroundwaterRecord(NamedTuple):
    interval: object
    physical: object
    valid: object
    accepted_endpoint: object  # original deferred prefix, separate from completed interval


def deferred_groundwater_drainage(water):
    """Signed record-length liquid discharge, excluding separate solid ice."""
    drainage=water.aquifer.baseflow
    if water.perched is not None: drainage=drainage+water.perched.drainage
    if water.drainage_surface is not None: drainage=drainage+water.drainage_surface.runoff
    return drainage


def add_deferred_groundwater_runoff(integrated,water,timestep):
    """Add deferred baseflow/perched/drainage runoff to vegetation QRUNOFF once."""
    vegetation=getattr(integrated,'vegetation',None)
    surface=None if vegetation is None else getattr(vegetation,'surface_fluxes',None)
    if surface is None:
        return integrated
    return integrated._replace(vegetation=vegetation._replace(
        surface_fluxes=surface._replace(
            runoff=surface.runoff+timestep*deferred_groundwater_drainage(water))))


def deferred_groundwater_proposal(candidate,physical,water_input,water_loss,held_aquifer,
                                  timestep,*,rates=None):
    """Adapt one trial while holding the whole aquifer state.

    ``candidate`` is the physical proposal whose land stores have already been
    advanced; its aquifer is replaced by ``held_aquifer`` (the record-start
    state).  The signed exchange is routed into the prefix loss and the
    advected bottom heat into the prefix output so the interval ledger closes
    against the held store.  Both are also exposed as integrable rates.
    """
    water=physical.water
    pre=water.aquifer.pre_drainage
    if pre is None or water.aquifer.drainage is not None:
        raise ValueError('adaptive source groundwater callback must defer drainage')
    dt=jnp.asarray(timestep)
    safe_dt=jnp.where(dt>0.,dt,1.)
    recharge=pre.table.aquifer_water_change/safe_dt
    exchange=pre.incoming_energy/safe_dt
    old_energy=4188.*held_aquifer.water*(held_aquifer.temperature-273.15)
    consistent=(jnp.isfinite(dt)&(dt>0.)
        &(jnp.abs(pre.old_aquifer_water-held_aquifer.water)<1e-12)
        &(jnp.abs(pre.old_aquifer_energy-old_energy)<1e-6))
    state=candidate._replace(land=candidate.land._replace(aquifer=held_aquifer))
    values=DeferredGroundwaterRates(physical_surface_runoff(water),water.runoff,
        recharge,pre.recharge.rate,exchange,rates)
    return IntervalProposal(state,water_input,water_loss+recharge,
        physical.energy_input,physical.energy_output+exchange,
        physical.valid&consistent,values,physical)


def finish_deferred_groundwater_record(initial,interval,duration,grid,hydraulics,thermal,parameters,*,
        perched_parameters=None,phase_change_model=None,maximum_ponding=2.,
        hydrologic_layers=None,bedrock=None):
    """Rebuild the charged aquifer once and drain it over the source duration.

    Prefix runoff is restored to its record mean for the soil/gas boundary.
    The accepted integrated recharge mass and advected heat are applied to the
    held aquifer exactly once.  The actual accepted pre-drainage soil is then
    drained once through the existing source groundwater stages; discharge
    runoff/heat enter the whole-record ledger and vegetation QRUNOFF exactly
    once.  A valid receipt gates atomic host acceptance; rollback keeps the
    original accepted endpoint separate.
    """
    if interval.endpoint is None or not isinstance(interval.integrated_rates,DeferredGroundwaterRates):
        raise ValueError('accepted deferred endpoint and groundwater integrals required')
    if getattr(interval.endpoint.water.aquifer,'drainage',None) is not None:
        raise ValueError('interval endpoint must precede source groundwater drainage')
    endpoint=interval.endpoint;rates=interval.integrated_rates
    dt=jnp.asarray(duration);safe_dt=jnp.where(dt>0.,dt,1.)
    held=initial.land.aquifer;held_state=interval.state.land.aquifer
    coherent=(interval.valid&interval.completed&jnp.isfinite(dt)&(dt>0.)
        &(jnp.abs(interval.elapsed-dt)<1e-10)&(interval.accepted_steps>0)
        &(jnp.abs(held_state.water-held.water)<1e-12)
        &(jnp.abs(held_state.water_table_depth-held.water_table_depth)<1e-12)
        &(jnp.abs(held_state.temperature-held.temperature)<1e-12))
    h=layer_count(grid,hydrologic_layers);hg=hydrologic_grid(grid,h)
    hp=hydrologic_parameters(hydraulics,grid,h)
    table=advance_water_table(hg,hp,held.water_table_depth,rates.table_recharge/safe_dt,
        dt,parameters.minimum_specific_yield,source_boundaries=True)
    # Accepted integrated recharge mass and advected heat, applied once.
    old_energy=4188.*held.water*(held.temperature-273.15)
    mass=held.water+rates.recharge
    energy=old_energy+rates.exchange_heat
    temperature=jnp.where(mass>0.,
        273.15+energy/(4188.*jnp.where(mass>0.,mass,1.)),held.temperature)
    charged=AquiferState(mass,table.depth,temperature)
    mass_consistent=(jnp.isfinite(rates.recharge)&jnp.isfinite(table.aquifer_water_change)
        &(jnp.abs(rates.recharge-table.aquifer_water_change)
          <1e-8*(1.+jnp.abs(rates.recharge))))
    record_valid=(coherent&table.valid&mass_consistent
        &jnp.isfinite(mass)&(mass>=0.)&jnp.isfinite(temperature)&(temperature>=273.15)
        &jnp.isfinite(energy))
    recharge=GroundwaterRecharge(rates.table_recharge/safe_dt,rates.table_recharge/safe_dt,
        table.table_layer,record_valid)
    prepared=GroundwaterPreDrainage(SoilState(*(x[...,:h] for x in interval.state.land.soil)),
        charged,recharge,table,rates.recharge/safe_dt,rates.exchange_heat,
        old_energy,held.water,record_valid)
    zero=jnp.zeros_like(charged.water)
    aquifer=GroundwaterStep(charged,prepared.soil,zero,zero,zero,zero,zero,zero,
        record_valid,recharge,table,None,prepared)
    pre_state=interval.state.land._replace(aquifer=charged)
    water=endpoint.water._replace(state=pre_state,aquifer=aquifer,
        runoff=rates.runoff/safe_dt,record_surface_runoff=rates.surface_runoff/safe_dt,
        water_residual=interval.water_residual,valid=record_valid)
    # The prefix output carries the held-aquifer exchange as a staging output.
    # It is now internal to the charged aquifer, so remove it from the
    # whole-record boundary before the drainage discharge heat is added.
    physical=endpoint._replace(state=pre_state,water=water,
        energy_input=interval.energy_input/safe_dt,
        energy_output=interval.energy_output/safe_dt-rates.exchange_heat/safe_dt,
        energy_residual=interval.energy_residual,valid=record_valid)
    physical=finish_groundwater_land(grid,initial.land,physical,hydraulics,thermal,dt,
        parameters,phase_change_model=phase_change_model,maximum_ponding=maximum_ponding,
        hydrologic_layers=hydrologic_layers,bedrock=bedrock,
        perched_parameters=perched_parameters)
    water=physical.water
    drainage=deferred_groundwater_drainage(water)
    # Prefix loss contains the held exchange receipt; subtract it once because
    # it is now represented by the reconstructed aquifer store.
    loss=interval.water_loss-rates.recharge+dt*drainage
    ei=physical.energy_input*dt;eo=physical.energy_output*dt
    residual=total_water(physical.state)-total_water(initial.land)-interval.water_input+loss
    heat=physical.energy_residual
    valid=(record_valid&physical.valid
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-7)
        &jnp.isfinite(heat)&(jnp.abs(heat)<1e-4)
        &(jnp.abs(residual-water.water_residual)<1e-8))
    receipt=SourceRecordReceipt(dt,interval.accepted_steps,valid)
    physical=physical._replace(water=water._replace(source_record=receipt,
        water_residual=residual,valid=valid),energy_residual=heat,valid=valid)
    integrated=add_deferred_groundwater_runoff(rates,water,dt)
    # Only a valid drainage receipt may add runoff to the physical prefix.
    integrated=jax.tree.map(lambda corrected,prefix:jnp.where(valid,corrected,prefix),
        integrated,rates)
    completed=interval._replace(state=interval.state._replace(land=physical.state),
        water_loss=loss,energy_input=ei,energy_output=eo,water_residual=residual,
        energy_residual=heat,valid=valid,integrated_rates=integrated,endpoint=physical)
    return DeferredGroundwaterRecord(completed,physical,valid,endpoint)
