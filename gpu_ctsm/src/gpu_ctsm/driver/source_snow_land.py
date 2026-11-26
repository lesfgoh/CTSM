"""Fixed-identity thermal land solve followed by source snow topology."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SnowLayers
from ..state.snow_optics import SnowOpticalMemory
from ..biogeophys.phase_change import decode_enthalpy,CP_WATER
from ..biogeophys.snow_topology import SnowTopologyState
from ..biogeophys.snow_layers import LayeredSnowStep
from ..biogeophys.soil_thermal import thermal_properties
from ..biogeophys.soil_domain import layer_count,hydrologic_parameters
from ..biogeophys.surface_water import route_surface_water
from ..radiation.snow_absorption import _bottom_align
from .fractional_land import fractional_land_step
from .snow_topology import update_snow_topology
from .snow_thermal_transfer import apply_snow_topology
from .water_cycle import total_water
from .land import land_enthalpy


class SourceSnowLandOutput(NamedTuple):
    land: object  # FractionalLandOutput with final stores and amended journals
    memory: SnowOpticalMemory  # source-remapped, not yet aged for next optics
    topology: object
    thermal_transfer: object
    refreeze_rate: jax.Array  # source fixed-index lookup on final top-down grid
    refreeze_fixed: jax.Array  # bottom-aligned allocated slots, for host-record integration
    source_energy_change: jax.Array  # J/m2, explicit numerical source term
    valid: jax.Array


def finish_source_snow_land_step(grid,initial,physical,memory,parameters,hydraulics,thermal,timestep,*,
                                 maximum_ponding=2.,hydrologic_layers=None,bedrock=None,
                                 groundwater_parameters=None,phase_change_model=None,perched_parameters=None,non_aquifer_parameters=None,defer_record_drainage=False):
    """Apply source snow events AFTER the solved surface/thermal root.

    The physical step must use snow_remap_layers=False and must not perform
    the older bulk-collapse stage. Incoming memory belongs to the initial
    snow layers. Zero-mass layers retain identities until source removal.
    Unresolved columns bypass resolved topology while preserving their store.
    Grain aging and scheduled optics follow at the completed record boundary.
    """
    if not isinstance(initial.snow,SnowLayers) or not isinstance(physical.water.snow,LayeredSnowStep):
        raise ValueError('source snow land requires SnowLayers')
    if (getattr(physical.water.aquifer,'pre_drainage',None) is not None
            and physical.water.aquifer.drainage is None and groundwater_parameters is None):
        raise ValueError('deferred source groundwater must be completed after topology')
    if physical.water.non_aquifer_prepared is not None and physical.water.aquifer.drainage is None and non_aquifer_parameters is None:
        raise ValueError('deferred non-aquifer drainage must be completed after topology')
    land=physical.state;heat=physical.water.snow
    if memory.radius.shape!=land.snow.water.shape or memory.aerosol.shape!=memory.radius.shape+(8,):
        raise ValueError('snow memory must match layer grid and eight aerosol stores')
    no_layers=jnp.asarray(False) if physical.water.unresolved_snow_mask is None else physical.water.unresolved_snow_mask
    stage_snow=SnowLayers(*[jnp.where(jnp.asarray(no_layers)[...,None],0.,x) for x in land.snow])
    phase=decode_enthalpy(stage_snow.water,stage_snow.enthalpy)
    active=(~jnp.asarray(no_layers)[...,None])&((memory.radius>0)|heat.thermal_active|(stage_snow.water>0))
    radius=jnp.where(active,jnp.where(memory.radius>0,memory.radius,parameters.minimum_radius),0.)
    state=SnowTopologyState(phase.liquid,phase.ice,phase.temperature,stage_snow.depth,radius,
        jnp.where(active[...,None],memory.aerosol,0.),active)
    topology=update_snow_topology(state,parameters)
    h=layer_count(grid,hydrologic_layers);hp=hydrologic_parameters(hydraulics,grid,h)
    domain=dict(hydrologic_layers=h,bedrock=bedrock)
    props=thermal_properties(grid,land.soil.temperature,land.soil.liquid,land.soil.ice,hp.porosity,thermal,**domain)
    dry=props.heat_capacity[...,0]-4188.*land.soil.liquid[...,0]-2117.27*land.soil.ice[...,0]
    transfer=apply_snow_topology(land._replace(snow=stage_snow),topology,dry,hp.porosity[...,0],
        grid.thickness[0],hp.saturated_suction[...,0],hp.exponent[...,0])
    snow=SnowLayers(*[jnp.where(jnp.asarray(no_layers)[...,None],old,new) for old,new in zip(land.snow,transfer.state.snow)])
    final=transfer.state._replace(snow=snow)
    # The transfer's new pond water is routed once, with no reinfiltration.
    routed=route_surface_water(final.surface,0.,273.15,0.,timestep,maximum_ponding)
    final=final._replace(surface=routed.state)
    n=active.shape[-1];oldcount=jnp.sum(active,axis=-1);newcount=jnp.sum(topology.state.active,axis=-1)
    fixed=_bottom_align(jnp.where(active,heat.refreeze_rate,0.),oldcount)
    index=jnp.clip(jnp.arange(n)+(n-newcount[...,None]),0,n-1)
    refreeze=jnp.where(topology.state.active,jnp.take_along_axis(fixed,index,axis=-1),0.)
    new_memory=SnowOpticalMemory(topology.state.radius,topology.state.aerosol,memory.unresolved_radius)
    numerical=topology.removal.internal_energy_change
    exported=routed.runoff+topology.removal.discarded_water/timestep
    export_heat=CP_WATER*routed.runoff*(routed.water_temperature-273.15)+topology.removal.discarded_enthalpy/timestep
    energy_in=physical.energy_input+numerical/timestep
    energy_out=physical.energy_output+export_heat
    water_change=total_water(final)-total_water(land)+exported*timestep
    water_residual=physical.water.water_residual+water_change
    energy=(land_enthalpy(grid,final,hp.porosity,thermal,**domain)-
        land_enthalpy(grid,initial,hp.porosity,thermal,**domain))/timestep-energy_in+energy_out
    unresolved=jnp.asarray(no_layers)|transfer.unresolved_snow
    unresolved=unresolved&(jnp.sum(final.snow.water,axis=-1)>0)
    valid=(physical.valid&~heat.remapped&topology.valid&transfer.valid&props.valid&routed.valid&
        ~jnp.asarray(parameters.lake)&jnp.asarray(parameters.soil_receiver)&
        jnp.isfinite(water_residual)&(jnp.abs(water_residual)<1e-8)&jnp.isfinite(energy)&(jnp.abs(energy)<1e-4))
    water=physical.water._replace(state=final,runoff=physical.water.runoff+exported,
        water_residual=water_residual,valid=valid,unresolved_snow_mask=unresolved,topology_surface=routed)
    result=physical._replace(state=final,water=water,energy_input=energy_in,energy_output=energy_out,
        energy_residual=energy,valid=valid)
    if groundwater_parameters is not None:
        from .finish_groundwater_land import finish_groundwater_land
        result=finish_groundwater_land(grid,initial,result,hydraulics,thermal,timestep,
            groundwater_parameters,phase_change_model=phase_change_model,maximum_ponding=maximum_ponding,
            hydrologic_layers=hydrologic_layers,bedrock=bedrock,perched_parameters=perched_parameters)
        valid=result.valid
    if non_aquifer_parameters is not None and not defer_record_drainage:
        from .finish_non_aquifer_land import finish_non_aquifer_land
        result=finish_non_aquifer_land(grid,initial,result,hydraulics,thermal,timestep,
            non_aquifer_parameters,perched_parameters,hydrologic_layers=hydrologic_layers,bedrock=bedrock)
        valid=result.valid
    return SourceSnowLandOutput(result,new_memory,topology,transfer,refreeze,fixed,numerical,valid)


def source_fractional_land_step(grid,state,hydraulics,thermal,forcing,energy_inputs,transfer,physiology,
        root_fractions,closing_suction,opening_suction,timestep,interception_parameters,aquifer_parameters,
        surfaces,*,snow_memory,topology_parameters,**options):
    """Thermal/canopy root -> source topology/receipts -> final land candidate.

    Uses the existing conservative implicit heat/phase algorithm, not the
    Fortran's lagged SoilTemperature update. Source topology, store transfer
    and refreezing-index ordering are explicit; full thermal equivalence is
    not inferred from this composition. Outer interval/clock owns the commit.
    """
    options=dict(options)
    defer_record_drainage=options.pop('defer_record_drainage',False)
    if defer_record_drainage and options.get('non_aquifer_parameters') is None:
        raise ValueError('adaptive source-snow deferral requires non-aquifer parameters')
    if options.get('non_aquifer_parameters') is not None:
        options['defer_non_aquifer_drainage']=True
    if options.pop('snow_remap_layers',False):raise ValueError('source topology requires fixed thermal layer identity')
    if options.get('snow_minimum_layer_depth') is not None:raise ValueError('source topology owns snow collapse')
    if options.get('groundwater_parameters') is not None:
        if options.get('pond_freezing',False):
            raise ValueError('post-topology groundwater pond freezing needs explicit optical-memory staging')
        options['defer_groundwater_drainage']=True
    physical=fractional_land_step(grid,state,hydraulics,thermal,forcing,energy_inputs,transfer,physiology,
        root_fractions,closing_suction,opening_suction,timestep,interception_parameters,aquifer_parameters,
        surfaces,snow_remap_layers=False,**options)
    return finish_source_snow_land_step(grid,state,physical,snow_memory,topology_parameters,
        hydraulics,thermal,timestep,maximum_ponding=options.get('maximum_ponding',2.),
        hydrologic_layers=options.get('hydrologic_layers'),bedrock=options.get('bedrock'),
        groundwater_parameters=options.get('groundwater_parameters'),phase_change_model=options.get('phase_change_model'),
        perched_parameters=options.get('perched_parameters'),non_aquifer_parameters=options.get('non_aquifer_parameters'),
        defer_record_drainage=defer_record_drainage)


def prepare_source_snow_optics(output,grid,soil_color,snow_flux_fraction,snow_albedo_fraction,
        next_coszen,air_temperature,timestep,grain_fits,grain_parameters,radiation_tables,*,
        shape,bc_internal,dust_internal,**options):
    """Age/remap optical memory using this step's heat-stage refreezing rates.

    For a single completed physical record, snowfall comes from the actual
    interception result. Multi-substep hosts must integrate snowfall and
    fixed-index refreezing rates before invoking record-boundary aging.
    """
    from .snow_optics import prepare_snow_optics
    transfer=output.thermal_transfer._replace(state=output.land.state,
        unresolved_snow=output.land.water.unresolved_snow_mask,valid=output.valid)
    return prepare_snow_optics(transfer,output.topology,grid,soil_color,snow_flux_fraction,
        snow_albedo_fraction,next_coszen,output.land.water.interception.snow_throughfall,
        output.refreeze_rate,air_temperature,timestep,grain_fits,grain_parameters,radiation_tables,
        shape=shape,bc_internal=bc_internal,dust_internal=dust_internal,
        previous_unresolved_radius=output.memory.unresolved_radius,**options)
