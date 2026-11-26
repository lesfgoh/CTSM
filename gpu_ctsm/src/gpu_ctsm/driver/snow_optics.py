"""Post-topology grain aging and next-record SNICAR/ground optical proposal."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.snow_optics import SnowOpticalMemory
from ..biogeophys.snow_grain import age_snow_grains,GrainUpdate
from ..biogeophys.ground_albedo import soil_albedo_from_state,ground_albedo,GroundAlbedo
from ..radiation.snow_radiation import snow_radiation,SnowRadiation


class SnowOpticalProposal(NamedTuple):
    memory: SnowOpticalMemory
    grain: GrainUpdate
    radiation: SnowRadiation
    ground: GroundAlbedo
    valid: jax.Array
    memory_valid: jax.Array  # record memory is independent of whether RT is scheduled


def prepare_snow_optics(thermal,topology,grid,soil_color,snow_flux_fraction,snow_albedo_fraction,
        next_coszen,snowfall_rate,refreeze_rate,air_temperature,timestep,grain_fits,grain_parameters,
        radiation_tables,*,shape,bc_internal,dust_internal,soil_color_classes=20,
        subgrid_fluxes=True,previous_unresolved_radius=0.,validity_policy='strict'):
    """Prepare grain memory and the NEXT optical response after accepted heat.

    Source order is topology -> AerosolMasses -> SnowAge_grain -> albedo.
    Thermal receiver equilibration is the declared host adapter. Refreezing
    rates must be supplied on the source's final layer index grid (top-down
    prefix here); this routine never estimates them from net ice changes.
    Snowfall is ground snowfall after interception, per column kg/m2/s.
    Flux and albedo snow fractions are distinct explicit host diagnostics.

    Grain memory updates every completed record; radiation/ground are optical
    candidates for scheduled doalb records. Caller must atomically commit
    thermal land, memory and the appropriate held/updated optical snapshot.
    This pure proposal does not change the radiation clock or commit trials.
    """
    state=topology.state;land=thermal.state
    active=state.active
    fraction=jnp.asarray(snow_flux_fraction)
    local_depth=state.depth/jnp.where(fraction>0,fraction,1.)[...,None]
    swe=jnp.sum(land.snow.water,axis=-1)
    unresolved=jnp.where(thermal.unresolved_snow,swe,0.)
    # AerosolMasses zeros inactive stores, including unresolved snow columns.
    aerosol=jnp.where(active[...,None],state.aerosol,0.)
    mass=jnp.where(active,state.liquid+state.ice,1.)
    concentration=aerosol/mass[...,None]
    grain=age_snow_grains(state.radius,state.temperature,local_depth,state.liquid,state.ice,
        refreeze_rate,active,fraction,land.soil.temperature[...,0],grid.thickness[0],snowfall_rate,
        air_temperature,timestep,grain_fits,grain_parameters,unresolved_snow=unresolved,
        previous_unresolved_radius=previous_unresolved_radius)
    memory=SnowOpticalMemory(grain.radius,aerosol,grain.unresolved_radius)
    soil=soil_albedo_from_state(land.soil,grid,soil_color,classes=soil_color_classes)
    substrate=jnp.stack((soil.value,soil.value),axis=-2)
    radiation=snow_radiation(grain.radius,state.liquid,state.ice,concentration,active,swe,
        substrate,next_coszen,radiation_tables,minimum_radius=grain_parameters.minimum,shape=shape,
        bc_internal=bc_internal,dust_internal=dust_internal,validity_policy=validity_policy)
    ground=ground_albedo(soil.value,soil.value,radiation.albedo[...,0,:],radiation.albedo[...,1,:],
        snow_albedo_fraction,resolved_snow=jnp.any(active,axis=-1),subgrid_fluxes=subgrid_fluxes)
    memory_valid=thermal.valid&topology.valid&grain.valid&jnp.isfinite(fraction)&(fraction>=0)&(fraction<=1)
    valid=memory_valid&soil.valid&radiation.valid&ground.valid
    return SnowOpticalProposal(memory,grain,radiation,ground,valid,memory_valid)


class ClockedSnowInterval(NamedTuple):
    interval: object
    clock: object
    memory: SnowOpticalMemory
    committed: jax.Array


def commit_snow_clocked_interval(interval,initial_state,initial_memory,clock,candidate,doalb,
                                  proposal,*,validity_policy='strict',candidate_valid=True):
    """Commit land, every-record grain memory and scheduled optics atomically.

    The interval must already contain the accepted post-topology thermal land
    state. Cold first-record FATES-only updates preserve source ground/SNICAR
    defaults. On held optical records, only memory_valid is required from the
    snow proposal; unconsumed RT candidates cannot reject valid grain memory.
    Failure or an exhausted interval restores all stores and clock counters.
    """
    from .radiation_clock import commit_clocked_interval
    if clock.snow is None:raise ValueError('initialize radiation clock with snow_capacity')
    if jax.tree.structure(initial_memory)!=jax.tree.structure(proposal.memory) or any(
        jnp.shape(a)!=jnp.shape(b) for a,b in zip(jax.tree.leaves(initial_memory),jax.tree.leaves(proposal.memory))):
        raise ValueError('snow microphysical memory must retain capacities/shapes')
    ready=interval._replace(valid=interval.valid&proposal.memory_valid)
    result=commit_clocked_interval(ready,initial_state,clock,candidate,doalb,
        candidate_valid=jnp.asarray(candidate_valid,bool)&((~jnp.asarray(doalb,bool))|proposal.valid),validity_policy=validity_policy,
        ground=proposal.ground,snow=proposal.radiation)
    memory=jax.tree.map(lambda new,old:jnp.where(result.committed,new,old),proposal.memory,initial_memory)
    return ClockedSnowInterval(result.interval,result.clock,memory,result.committed)
