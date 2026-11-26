"""Source first-step daily carbon window, including the current canopy flux."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.carbon import DailyCarbonState
from ..biogeochem.carbon_balance import accumulate_carbon_totals,daily_carbon_budget
from .source_calendar import source_daily_dynamics_gate
from .carbon_day import carbon_day_stage


class SourceCarbonPhase(NamedTuple):
    buffer: DailyCarbonState
    time_of_day: jax.Array  # previous accepted step-end TOD
    timestep: jax.Array  # source land dt, never an adaptive physical substep
    first_window_seconds: jax.Array
    first_dynamics: jax.Array
    records: jax.Array


class SourceCarbonInitialization(NamedTuple):
    state: SourceCarbonPhase
    valid: jax.Array


def cold_source_carbon_phase(cohorts,start_time_of_day,land_timestep):
    """Actual cold zero accumulators; no fictitious completed preceding day.

    This host contract supports fixed integer-second dt dividing a no-leap
    day. A restart must restore the complete phase state instead.
    """
    z=jnp.zeros(cohorts,dtype=jnp.float64)
    tod=jnp.asarray(start_time_of_day,dtype=jnp.float64);dt=jnp.asarray(land_timestep,dtype=jnp.float64)
    gate=source_daily_dynamics_gate(tod,dt)
    span=jnp.mod(dt-tod,86400.)
    span=jnp.where(span==0.,86400.,span)
    valid=gate.valid&(dt<86400.)&(jnp.mod(86400.,dt)==0.)&(jnp.mod(tod,dt)==0.)
    state=SourceCarbonPhase(DailyCarbonState(z,z,z,z),tod,dt,span,jnp.array(True),jnp.array(0,jnp.int32))
    return SourceCarbonInitialization(state,valid)


class SourceCarbonRecord(NamedTuple):
    state: SourceCarbonPhase  # proposed post-dynamics/reset phase
    daily: DailyCarbonState  # accumulation INCLUDING this record; consume only when due and valid
    window_seconds: jax.Array
    due: jax.Array
    initial_records: jax.Array
    valid: jax.Array


def prepare_source_carbon_record(initial,totals,elapsed,current_time_of_day,*,active=True):
    """CanopyFluxes -> wrap_accumulatefluxes -> AccumulateFluxes_ED -> dynamics.

    No daily budget is fabricated before this record is accumulated. At the
    first cold dynamics gate the real partial window is used without scaling
    its flux totals to a full day. Later gates require a full 86400 seconds.
    Plant/soil/gas/optical acceptance must still select the proposal atomically.
    """
    gate=source_daily_dynamics_gate(current_time_of_day,initial.timestep)
    accumulated=accumulate_carbon_totals(initial.buffer,totals,elapsed,active=active)
    daily=accumulated.state
    span=jnp.where(initial.first_dynamics,initial.first_window_seconds,86400.)
    coherent=(jnp.abs(jnp.asarray(current_time_of_day)-jnp.mod(initial.time_of_day+initial.timestep,86400.))<1e-10)
    ready=jnp.all(jnp.where(active,jnp.abs(daily.elapsed-span)<1e-8,True))
    valid=(gate.valid&coherent&(initial.timestep<86400.)&(jnp.mod(86400.,initial.timestep)==0.)
        &jnp.isfinite(initial.first_window_seconds)&(initial.first_window_seconds>0.)&(initial.first_window_seconds<=86400.)
        &jnp.isfinite(elapsed)&(jnp.abs(elapsed-initial.timestep)<1e-10)
        &jnp.all(accumulated.valid)&(~gate.due|ready))
    buffer=jax.tree.map(lambda x:jnp.where(gate.due,0.,x),daily)
    candidate=SourceCarbonPhase(buffer,jnp.asarray(current_time_of_day,dtype=initial.time_of_day.dtype),
        initial.timestep,initial.first_window_seconds,initial.first_dynamics&~gate.due,initial.records+1)
    return SourceCarbonRecord(candidate,daily,span,gate.due,initial.records,valid)


def source_phase_carbon_budget(proposal,growth_fraction,storage,*,active=True):
    """Source growth tax on the actual window, including a cold partial one.

    No 86400/window rescaling: EDMain uses accumulated kgC/individual as-is.
    Daily cohort turnover/phenology/allocation remains the outer driver's job.
    """
    budget=daily_carbon_budget(proposal.daily,growth_fraction,storage,active=active,day_seconds=proposal.window_seconds)
    return budget._replace(valid=budget.valid&proposal.valid&proposal.due,
        allocation_ready=budget.allocation_ready&proposal.valid&proposal.due)


def source_phase_carbon_day(proposal,plants,targets,turnover_parameters,growth_fraction,
        priority,canopy_layer,is_drought,**options):
    """Actual daily turnover/allocation on the gated source accumulation.

    A cold partial carbon window changes only budget-span validation, not
    rates, growth tax or once-per-dynamics turnover. Full physical/phenology/
    litter/BGC/optics acceptance must still gate publication and buffer reset.
    """
    stage=carbon_day_stage(plants,proposal.daily,targets,turnover_parameters,growth_fraction,
        priority,canopy_layer,is_drought,carbon_window_seconds=proposal.window_seconds,**options)
    return stage._replace(valid=stage.valid&proposal.valid&proposal.due)


class SourceCarbonCommit(NamedTuple):
    state: SourceCarbonPhase
    committed: jax.Array


def commit_source_carbon_record(initial,proposal,record_valid):
    valid=(proposal.valid&jnp.asarray(record_valid,bool)&(proposal.initial_records==initial.records)
        &(proposal.state.records==initial.records+1))
    state=jax.tree.map(lambda new,old:jnp.where(valid,new,old),proposal.state,initial)
    return SourceCarbonCommit(state,valid)


def patch_carbon_window(proposal, slot):
    """Select one row of a patch-first daily window, retaining the site clock."""
    if proposal.daily.gross.ndim != 2:
        raise ValueError('patch window requires explicit patch and cohort axes')
    daily = jax.tree.map(lambda x: x[slot], proposal.daily)
    buffer = jax.tree.map(lambda x: x[slot], proposal.state.buffer)
    return proposal._replace(daily=daily, state=proposal.state._replace(buffer=buffer))
