"""Accepted-substep snow memory/rates and record-boundary optical transactions."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SnowLayers
from ..state.snow_optics import EvolvingSnowMemory,cold_snow_optical_memory
from ..biogeophys.phase_change import decode_enthalpy
from ..biogeophys.snow_topology import SnowTopologyState
from .snow_optics import prepare_snow_optics,commit_snow_clocked_interval


class SnowRecordRates(NamedTuple):
    snowfall: jax.Array  # ground snowfall after interception, kg/m2/s
    refreeze_fixed: jax.Array  # bottom-aligned allocated snow slots, kg/m2/s


class _ThermalReadout(NamedTuple):
    state: object
    unresolved_snow: jax.Array
    valid: jax.Array


class _TopologyReadout(NamedTuple):
    state: SnowTopologyState
    valid: jax.Array


def initialize_evolving_snow(state,minimum_radius,*,optical_memory=None):
    """Attach explicit optical/phase memory from the given physical snow state.

    Unprovided aerosol stores initialize to source cold zeros. Source restart
    users should restore their serialized EvolvingSnowMemory instead. Phase
    diagnostics are read from current thermal mass/enthalpy, not guessed from
    the experiment's unavailable original initial state.
    """
    snow=state.land.snow
    if not isinstance(snow,SnowLayers):raise ValueError('source snow requires SnowLayers')
    phase=decode_enthalpy(snow.water,snow.enthalpy)
    active=(snow.water>0)&~jnp.asarray(state.unresolved_snow)[...,None]
    unresolved=jnp.where(state.unresolved_snow,jnp.sum(snow.water,axis=-1),0.)
    if optical_memory is None:
        optical_memory=cold_snow_optical_memory(active,minimum_radius,unresolved_snow_water=unresolved)
    fraction=jnp.where(active,phase.liquid/jnp.where(snow.water>0,snow.water,1.),0.)
    memory=EvolvingSnowMemory(optical_memory,jnp.where(active,phase.temperature,0.),fraction,active)
    return state._replace(snow_optics=memory)


def snow_record_rate_template(state):
    if not isinstance(state.snow_optics,EvolvingSnowMemory):raise ValueError('initialize evolving snow memory')
    optics=state.snow_optics.optics
    from .water_cycle import total_water
    batch=jnp.shape(total_water(state.land));dtype=jnp.result_type(optics.radius,1.)
    return SnowRecordRates(jnp.zeros(batch,dtype),jnp.zeros(batch+optics.radius.shape[-1:],dtype))


def snow_record_rates(output):
    """Return rates to pass to interval_proposal(..., rates=...).

    evolving_interval_step integrates them only on accepted recomputation;
    rejected diagnostic trials cannot change memory or these integrals.
    """
    if output.source_snow is None:raise ValueError('source snow topology must be selected')
    return SnowRecordRates(output.land.water.interception.snow_throughfall,output.source_snow.refreeze_fixed)


def prepare_record_snow_optics(interval,grid,soil_color,next_coszen,air_temperature,grain_fits,
        grain_parameters,radiation_tables,*,shape,bc_internal,dust_internal,snow_integrals=None,**options):
    """Age the final source phases once using accepted host-record integrals.

    Rates are averaged on fixed source indices, then looked up on the final
    layer grid. Source T/liquid fraction remain diagnostics beside the single
    physical mass/enthalpy store; they are not reconstructed by re-equilibrating
    a merged layer before SnowAge_grain. The source host's grain/RT ordering
    therefore survives layer-count changes within adaptive intervals.
    """
    state=interval.state;memory=state.snow_optics
    if not isinstance(memory,EvolvingSnowMemory):raise ValueError('initialize evolving snow memory')
    totals=interval.integrated_rates if snow_integrals is None else snow_integrals
    if not isinstance(totals,SnowRecordRates):raise ValueError('provide accepted SnowRecordRates integrals')
    duration=jnp.where(interval.elapsed>0,interval.elapsed,1.)
    active=memory.active;mass=jnp.where(active,state.land.snow.water,0.)
    liquid=mass*memory.liquid_fraction;ice=mass-liquid
    optics=memory.optics
    snapshot=SnowTopologyState(liquid,ice,memory.temperature,jnp.where(active,state.land.snow.depth,0.),
        optics.radius,optics.aerosol,active)
    valid=interval.valid&interval.completed&(interval.elapsed>0)&jnp.isfinite(totals.snowfall)&(totals.snowfall>=0)&\
        jnp.all(jnp.isfinite(totals.refreeze_fixed)&(totals.refreeze_fixed>=0),axis=-1)&jnp.all(jnp.where(active,
        jnp.isfinite(memory.liquid_fraction)&(memory.liquid_fraction>=0)&(memory.liquid_fraction<=1),True),axis=-1)
    n=active.shape[-1];count=jnp.sum(active,axis=-1)
    if totals.refreeze_fixed.shape!=active.shape:raise ValueError('fixed refreezing integrals must match snow capacity')
    index=jnp.clip(jnp.arange(n)+(n-count[...,None]),0,n-1)
    rate=jnp.where(active,jnp.take_along_axis(totals.refreeze_fixed/duration,index,axis=-1),0.)
    return prepare_snow_optics(_ThermalReadout(state.land,state.unresolved_snow,valid),
        _TopologyReadout(snapshot,valid),grid,soil_color,state.cover.flux_fraction,state.cover.albedo_fraction,
        next_coszen,totals.snowfall/duration,rate,air_temperature,interval.elapsed,grain_fits,grain_parameters,
        radiation_tables,shape=shape,bc_internal=bc_internal,dust_internal=dust_internal,
        previous_unresolved_radius=optics.unresolved_radius,**options)


def commit_evolving_snow_interval(interval,initial_state,clock,candidate,doalb,proposal,*,
                                  validity_policy='strict',candidate_valid=True):
    """Commit aged memory inside evolving state with land and held/refreshed optics."""
    if not isinstance(initial_state.snow_optics,EvolvingSnowMemory):raise ValueError('initialize evolving snow memory')
    memory=interval.state.snow_optics._replace(optics=proposal.memory)
    ready=interval._replace(state=interval.state._replace(snow_optics=memory))
    return commit_snow_clocked_interval(ready,initial_state,initial_state.snow_optics.optics,
        clock,candidate,doalb,proposal,validity_policy=validity_policy,candidate_valid=candidate_valid)
