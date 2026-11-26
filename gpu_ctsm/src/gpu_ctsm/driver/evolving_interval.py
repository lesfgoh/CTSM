"""Bounded, conservative substeps around evolving snow and pond transitions."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.evolving_land import EvolvingLandState
from ..state.hydrology import SnowLayers
from ..biogeophys.unresolved_snow import bulk_snow
from .water_cycle import total_water

SNOW_APPEARS=1
SNOW_DISAPPEARS=2
SNOW_RESOLVES=4
SNOW_COLLAPSES=8
POND_APPEARS=16
POND_DISAPPEARS=32
SNOW_AREA_APPEARS=64
SNOW_AREA_DISAPPEARS=128


class IntervalProposal(NamedTuple):
    state: EvolvingLandState
    water_input: jax.Array  # mm/s, external rain + snow
    water_loss: jax.Array  # mm/s, signed ET + runoff + baseflow; dew is negative
    energy_input: jax.Array  # W/m2
    energy_output: jax.Array  # W/m2
    valid: jax.Array
    rates: object = None  # optional fixed-shape PyTree of additional rates
    endpoint: object = None  # last accepted boundary diagnostics; never time-integrated


def interval_proposal(output,forcing,*,rates=None):
    """Adapt evolving land, converting local canopy vapor to column area."""
    land=output.land
    fv=getattr(land,'canopy_fraction',1.)
    if getattr(land, 'patch_water', None) is None:
        canopy_loss = fv * (land.canopy.energy.exchange.wet_evaporation
                            + land.canopy.energy.exchange.transpiration)
    else:
        canopy_loss = land.patch_water.wet_evaporation + land.column_transpiration
    loss=(canopy_loss+land.ground.total.evaporation+land.water.runoff
          +land.water.aquifer.baseflow+getattr(land.water,'ice_runoff',0.))
    return IntervalProposal(output.state,forcing.rain+forcing.snow,loss,
        land.energy_input,land.energy_output,output.valid,rates)


class IntervalTrace(NamedTuple):
    used: jax.Array  # (max_attempts,), includes rejected trials
    elapsed: jax.Array  # s at trial start
    timestep: jax.Array  # s, common batch grid
    accepted: jax.Array
    event: jax.Array  # (max_attempts, ...batch), bit flags above
    proposal_valid: jax.Array  # (...batch), includes independent ledgers


class EvolvingIntervalOutput(NamedTuple):
    state: EvolvingLandState
    elapsed: jax.Array
    water_input: jax.Array  # integrated mm
    water_loss: jax.Array  # integrated mm
    energy_input: jax.Array  # integrated J/m2
    energy_output: jax.Array  # integrated J/m2
    water_residual: jax.Array  # mm, independent outer interval ledger
    energy_residual: jax.Array  # W/m2, outer interval ledger
    accepted_steps: jax.Array
    event_steps: jax.Array  # per batch column
    completed: jax.Array
    failed: jax.Array  # invalid proposal at the minimum step
    exhausted: jax.Array  # attempt capacity reached before completion
    trace: IntervalTrace
    valid: jax.Array  # transaction: do not commit a partial interval
    integrated_rates: object = None  # rates * accepted dt, same PyTree structure
    endpoint: object = None  # last accepted proposal diagnostics; usable only on valid interval


def _normalize(state,batch):
    """Give optional scalar metadata the same leading axes as physical stores."""
    def values(value,layered=False):
        array=jnp.asarray(value)
        shape=batch+(array.shape[-1],) if layered else batch
        return jnp.broadcast_to(array.astype(jnp.result_type(array,1.)),shape)
    land=state.land
    land=land._replace(soil=type(land.soil)(*(values(x,True) for x in land.soil)),
        canopy=type(land.canopy)(*(values(x) for x in land.canopy)),
        surface=type(land.surface)(*(values(x) for x in land.surface)),
        snow=type(land.snow)(*(values(x,isinstance(land.snow,SnowLayers)) for x in land.snow)),
        aquifer=type(land.aquifer)(*(values(x) for x in land.aquifer)))
    snow_memory=state.snow_optics
    if snow_memory is not None:
        optical=snow_memory.optics
        aerosol=jnp.asarray(optical.aerosol)
        aerosol=jnp.broadcast_to(aerosol.astype(jnp.result_type(aerosol,1.)),batch+aerosol.shape[-2:])
        optical=type(optical)(values(optical.radius,True),aerosol,values(optical.unresolved_radius))
        active=jnp.asarray(snow_memory.active,bool)
        active=jnp.broadcast_to(active,batch+active.shape[-1:])
        snow_memory=type(snow_memory)(optical,values(snow_memory.temperature,True),
            values(snow_memory.liquid_fraction,True),active)
    return EvolvingLandState(land,type(state.cover)(*(values(x) for x in state.cover)),
        values(state.previous_snow_drainage),jnp.broadcast_to(jnp.asarray(state.unresolved_snow,dtype=bool),batch),
        state.auxiliary,snow_memory)


def transition_events(old,new,mass_tolerance=1e-8):
    """Classify physical/representation changes without changing store masses."""
    a=bulk_snow(old.land.snow).water>mass_tolerance
    b=bulk_snow(new.land.snow).water>mass_tolerance
    na=jnp.asarray(old.unresolved_snow,dtype=bool);nb=jnp.asarray(new.unresolved_snow,dtype=bool)
    pa=old.land.surface.water>mass_tolerance;pb=new.land.surface.water>mass_tolerance
    ca=old.cover.flux_fraction>0.;cb=new.cover.flux_fraction>0.
    return ((~a&b).astype(jnp.int32)*SNOW_APPEARS
        +(a&~b).astype(jnp.int32)*SNOW_DISAPPEARS
        +(a&b&na&~nb).astype(jnp.int32)*SNOW_RESOLVES
        +(a&b&~na&nb).astype(jnp.int32)*SNOW_COLLAPSES
        +(~pa&pb).astype(jnp.int32)*POND_APPEARS
        +(pa&~pb).astype(jnp.int32)*POND_DISAPPEARS
        +(a&b&~ca&cb).astype(jnp.int32)*SNOW_AREA_APPEARS
        +(a&b&ca&~cb).astype(jnp.int32)*SNOW_AREA_DISAPPEARS)


def evolving_interval_step(advance,state,timestep,energy_storage,*,minimum_timestep=1.,
        maximum_timestep=None,max_attempts=64,mass_tolerance=1e-8,rematerialize=True,
        rate_template=None,endpoint_template=None,differentiate=True):
    """Advance one external interval on an event-refined, shared batch grid.

    advance(state, elapsed_seconds, dt_seconds) is a pure callback returning
    IntervalProposal. It must prepare forcing/radiation for that subinterval;
    this routine neither interpolates weather nor scales flux rates. Every
    batch member uses the same grid; any transition or invalid member refines
    the entire batch. Fixed array/attempt capacities support jit and reverse AD.

    Changed presence/representation brackets are shortened to minimum_timestep.
    Valid ordinary proposals can remain long. Invalid proposals at the floor,
    or exhausted capacity, invalidate the entire transaction. Returned prefix
    stores are diagnostics in that case. No unmet demand is silently accepted.

    Controller decisions and event times are discrete. Gradients differentiate
    the accepted physical steps conditional on the selected time grid, not an
    implicit event-time root. A detached diagnostic trial precedes each commit:
    rejected nonlinear proposals do not enter the reverse pass.
    Accepted physics is rematerialized during reverse AD by default.
    Set differentiate=False for forward replay to reuse each accepted trial's
    state and journals. This disables gradients through the physical advance.
    Optional rates are integrated only on accepted substeps. rate_template
    defines their fixed PyTree shapes/dtypes (its values are ignored). Leaves
    must start with the land batch axes; remaining axes may be cohorts, etc.
    endpoint_template optionally defines diagnostics to retain from the last
    accepted recomputation (for example a deferred drainage boundary). They
    are not flux rates and must not be multiplied by dt or summed. Rejected
    trials cannot replace or differentiate these fields. An invalid interval
    may expose prefix diagnostics; they cannot authorize a host record commit.
    """
    if not isinstance(max_attempts,int) or max_attempts<1:
        raise ValueError('max_attempts must be a positive static integer')
    if jnp.ndim(timestep)!=0 or jnp.ndim(minimum_timestep)!=0:
        raise ValueError('interval and minimum timestep must be scalar; batch grid is shared')
    if jnp.ndim(mass_tolerance)!=0:raise ValueError('mass tolerance must be scalar')
    differentiable_advance=jax.checkpoint(advance) if rematerialize else advance
    batch=jnp.shape(total_water(state.land))
    state=_normalize(state,batch)
    duration=jnp.asarray(timestep,dtype=jnp.result_type(timestep,1.))
    floor=jnp.minimum(jnp.asarray(minimum_timestep),duration)
    maximum=duration if maximum_timestep is None else jnp.minimum(jnp.asarray(maximum_timestep),duration)
    if jnp.ndim(maximum)!=0:raise ValueError('maximum timestep must be scalar')
    initial_water=total_water(state.land)
    initial_energy=energy_storage(state)
    zero=jnp.zeros_like(initial_water)
    parameter_valid=(jnp.isfinite(duration)&(duration>0.)&jnp.isfinite(floor)&(floor>0.)
        &jnp.isfinite(maximum)&(maximum>0.)&jnp.isfinite(mass_tolerance)&(mass_tolerance>=0.))
    trace=IntervalTrace(jnp.zeros(max_attempts,bool),jnp.zeros(max_attempts,duration.dtype),
        jnp.zeros(max_attempts,duration.dtype),jnp.zeros(max_attempts,bool),
        jnp.zeros((max_attempts,)+batch,jnp.int32),jnp.zeros((max_attempts,)+batch,bool))
    integrated=jax.tree.map(lambda x:jnp.zeros_like(jnp.asarray(x,dtype=jnp.result_type(x,1.))),rate_template)
    endpoint=jax.tree.map(lambda x:jnp.zeros_like(jnp.asarray(x)),endpoint_template)
    # state, clock, next_dt, failed, integrated fluxes, counts, trace, extra rates
    carry=(state,jnp.zeros_like(duration),maximum,~parameter_valid,
        zero,zero,zero,zero,jnp.array(0,jnp.int32),jnp.zeros(batch,jnp.int32),trace,integrated,endpoint)
    def attempt(index,carry):
        old,time,next_dt,failed,wi,wo,ei,eo,count,events,history,integrals,last_endpoint=carry
        dt=jnp.minimum(next_dt,duration-time)
        # Stop every diagnostic output, including parameter dependence captured
        # by the callback closure. Only accepted recomputation is differentiated.
        trial=jax.tree.map(jax.lax.stop_gradient,advance(old,time,dt))
        trial=trial._replace(state=_normalize(trial.state,batch))
        water=total_water(trial.state.land)-total_water(old.land)-dt*(trial.water_input-trial.water_loss)
        heat=(energy_storage(trial.state)-energy_storage(old))/dt-trial.energy_input+trial.energy_output
        good=(trial.valid&jnp.isfinite(trial.water_input)&(trial.water_input>=0.)
            &jnp.isfinite(trial.water_loss)&jnp.isfinite(trial.energy_input)&jnp.isfinite(trial.energy_output)
            &jnp.isfinite(water)&(jnp.abs(water)<1e-7)&jnp.isfinite(heat)&(jnp.abs(heat)<1e-4))
        if jax.tree.structure(trial.rates)!=jax.tree.structure(integrals):
            raise ValueError('proposal rates must match rate_template structure')
        if jax.tree.structure(trial.endpoint)!=jax.tree.structure(last_endpoint):
            raise ValueError('proposal endpoint must match endpoint_template structure')
        for value,template in zip(jax.tree.leaves(trial.endpoint),jax.tree.leaves(last_endpoint)):
            if jnp.shape(value)!=jnp.shape(template) or jnp.asarray(value).dtype!=template.dtype:
                raise ValueError('endpoint leaves must match template shapes and dtypes')
        for rate,accumulator in zip(jax.tree.leaves(trial.rates),jax.tree.leaves(integrals)):
            if jnp.shape(rate)!=accumulator.shape or accumulator.shape[:len(batch)]!=batch:
                raise ValueError('rate leaves must match the template and start with land batch axes')
            good &= jnp.all(jnp.isfinite(rate)&jnp.isfinite(accumulator+dt*rate),
                axis=tuple(range(len(batch),jnp.ndim(rate))))
        event=transition_events(old,trial.state,mass_tolerance)
        small=dt<=floor
        accept=jnp.all(good)&(~jnp.any(event!=0)|small)
        failed=failed|(~jnp.all(good)&small)
        def commit(_):
            p=differentiable_advance(old,time,dt) if differentiate else trial
            return (_normalize(p.state,batch),wi+dt*p.water_input,wo+dt*p.water_loss,
                ei+dt*p.energy_input,eo+dt*p.energy_output,
                jax.tree.map(lambda acc,rate:acc+dt*rate,integrals,p.rates),p.endpoint)
        new,wi,wo,ei,eo,integrals,last_endpoint=jax.lax.cond(accept,commit,
            lambda _:(old,wi,wo,ei,eo,integrals,last_endpoint),operand=None)
        remaining=duration-time
        new_time=jnp.where(accept,jnp.where(dt>=remaining,duration,time+dt),time)
        next_dt=jnp.where(accept,jnp.minimum(2.*dt,maximum),jnp.maximum(.5*dt,floor))
        history=IntervalTrace(history.used.at[index].set(True),history.elapsed.at[index].set(time),
            history.timestep.at[index].set(dt),history.accepted.at[index].set(accept),
            history.event.at[index].set(event),history.proposal_valid.at[index].set(good))
        return (new,new_time,next_dt,failed,wi,wo,ei,eo,count+accept.astype(jnp.int32),
            events+(accept&(event!=0)).astype(jnp.int32),history,integrals,last_endpoint)
    def iteration(index,carry):
        working=(carry[1]<duration)&~carry[3]
        return jax.lax.cond(working,lambda c:attempt(index,c),lambda c:c,carry)
    final,time,_,failed,wi,wo,ei,eo,count,events,trace,integrals,endpoint=jax.lax.fori_loop(0,max_attempts,iteration,carry)
    water=total_water(final.land)-initial_water-wi+wo
    heat=(energy_storage(final)-initial_energy-ei+eo)/jnp.where(duration>0.,duration,1.)
    completed=(time==duration)&~failed
    exhausted=(time<duration)&~failed
    valid=(parameter_valid&completed&jnp.isfinite(water)&(jnp.abs(water)<1e-7)
        &jnp.isfinite(heat)&(jnp.abs(heat)<1e-4))
    return EvolvingIntervalOutput(final,time,wi,wo,ei,eo,water,heat,count,events,
        completed,failed,exhausted,trace,valid,integrals,endpoint)
