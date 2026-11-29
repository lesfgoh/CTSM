"""Adaptive physical prefix followed by one source-length drainage stage."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .evolving_interval import IntervalProposal
from .soil_gas_boundary import physical_surface_runoff
from .finish_non_aquifer_land import finish_non_aquifer_land
from .water_cycle import total_water
from .land import land_enthalpy
from ..biogeophys.soil_domain import hydrologic_parameters


class DeferredRecordRates(NamedTuple):
    surface_runoff: object
    runoff: object  # all physical prefix runoff, includes numerical topology export
    vegetation: object = None  # outer carbon/snow/SW rates, unchanged


class SourceRecordReceipt(NamedTuple):
    duration: object
    accepted_steps: object
    valid: object


def add_deferred_liquid_runoff(surface,water,timestep):
    """Add record-length liquid drainage to the accepted prefix integral.

    Accepted substeps integrate only the physical prefix runoff. The final
    accepted endpoint then drains once over the source duration; the record
    water balance uses that same perched and lateral export. Solid ice export
    is separate and is not part of archived QRUNOFF.
    """
    drainage=water.perched.drainage+water.aquifer.baseflow
    return surface._replace(runoff=surface.runoff+timestep*drainage)


def add_deferred_record_runoff(integrated,water,timestep):
    """Apply the completed drainage correction to optional vegetation rates."""
    vegetation=getattr(integrated,'vegetation',None)
    surface=None if vegetation is None else getattr(vegetation,'surface_fluxes',None)
    if surface is None:
        return integrated
    return integrated._replace(vegetation=vegetation._replace(
        surface_fluxes=add_deferred_liquid_runoff(surface,water,timestep)))


class DeferredNonAquiferRecord(NamedTuple):
    interval: object
    physical: object
    valid: object
    accepted_endpoint: object  # original deferred prefix, separate from completed interval


def deferred_non_aquifer_proposal(candidate,physical,water_input,water_loss,held_table,*,rates=None):
    """Adapt one trial; no soil/gas/clock history can advance here.

    Caller supplies actual EvolvingLandState/land output and physical fluxes.
    Forcing/radiation and vegetation remain its responsibility. Table metadata
    is held at the source record's initial value during all physical substeps;
    the final accepted endpoint retains its pre-topology diagnosis separately.
    """
    water=physical.water
    if water.non_aquifer_prepared is None or water.aquifer.drainage is not None:
        raise ValueError('adaptive non-aquifer callback must defer drainage')
    state=candidate._replace(land=candidate.land._replace(
        aquifer=candidate.land.aquifer._replace(water_table_depth=held_table)))
    values=DeferredRecordRates(physical_surface_runoff(water),water.runoff,rates)
    return IntervalProposal(state,water_input,water_loss,physical.energy_input,physical.energy_output,
        physical.valid,values,physical)


def finish_deferred_non_aquifer_record(initial,interval,duration,grid,hydraulics,thermal,parameters,
        perched_parameters,*,hydrologic_layers=None,bedrock=None):
    """Use only accepted final boundary; drain once over the source duration.

    Prefix ET, precipitation, heat and runoff were integrated on accepted
    physical steps. Soil/gas reactions have not run. This function restores
    record-mean surface runoff, finishes drainage, and rechecks whole-record
    budgets before issuing a receipt for atomic biogeochemical acceptance.
    It does not commit carbon, snow optics, vegetation or a host clock.
    """
    if interval.endpoint is None or not isinstance(interval.integrated_rates,DeferredRecordRates):
        raise ValueError('accepted deferred endpoint and runoff integrals required')
    endpoint=interval.endpoint
    if endpoint.water.non_aquifer_prepared is None or endpoint.water.aquifer.drainage is not None:
        raise ValueError('interval endpoint must precede non-aquifer drainage')
    dt=jnp.asarray(duration);safe_dt=jnp.where(dt>0.,dt,1.)
    coherent=(interval.valid&interval.completed&jnp.isfinite(dt)&(dt>0.)
        &(jnp.abs(interval.elapsed-dt)<1e-10)&(interval.accepted_steps>0))
    prefix=endpoint._replace(state=interval.state.land,
        water=endpoint.water._replace(state=interval.state.land,
            water_residual=interval.water_residual,valid=coherent,
            runoff=interval.integrated_rates.runoff/safe_dt,
            record_surface_runoff=interval.integrated_rates.surface_runoff/safe_dt),
        energy_input=interval.energy_input/safe_dt,energy_output=interval.energy_output/safe_dt,
        energy_residual=interval.energy_residual,valid=coherent)
    physical=finish_non_aquifer_land(grid,initial.land,prefix,hydraulics,thermal,dt,
        parameters,perched_parameters,hydrologic_layers=hydrologic_layers,bedrock=bedrock)
    water=physical.water
    loss=interval.water_loss+dt*(water.aquifer.baseflow+water.perched.drainage+water.ice_runoff)
    ei=physical.energy_input*dt;eo=physical.energy_output*dt
    residual=total_water(physical.state)-total_water(initial.land)-interval.water_input+loss
    hp=hydrologic_parameters(hydraulics,grid,hydrologic_layers)
    heat=(land_enthalpy(grid,physical.state,hp.porosity,thermal,hydrologic_layers=hydrologic_layers,bedrock=bedrock)
        -land_enthalpy(grid,initial.land,hp.porosity,thermal,hydrologic_layers=hydrologic_layers,bedrock=bedrock)-ei+eo)/safe_dt
    valid=(coherent&physical.valid&jnp.isfinite(residual)&(jnp.abs(residual)<1e-7)
        &jnp.isfinite(heat)&(jnp.abs(heat)<1e-4))
    receipt=SourceRecordReceipt(dt,interval.accepted_steps,valid)
    physical=physical._replace(water=water._replace(source_record=receipt,water_residual=residual,valid=valid),
        energy_residual=heat,valid=valid)
    integrated=add_deferred_record_runoff(interval.integrated_rates,water,dt)
    # Only a valid drainage receipt may add runoff to the physical prefix.
    integrated=jax.tree.map(lambda corrected,prefix:jnp.where(valid,corrected,prefix),
        integrated,interval.integrated_rates)
    completed=interval._replace(state=interval.state._replace(land=physical.state),water_loss=loss,
        energy_input=ei,energy_output=eo,water_residual=residual,energy_residual=heat,valid=valid,
        integrated_rates=integrated,endpoint=physical)
    return DeferredNonAquiferRecord(completed,physical,valid,endpoint)
