"""Conservative precipitation/store routing around the soil subsystem.

Fluxes from canopy/ground energy are explicit boundary inputs. This module
accounts for all water stores; it is not a replacement for canopy energy,
SNICAR or within-column saturated-zone redistribution.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp

from ..state.hydrology import CanopyWater,WaterCycleState,SnowLayers
from ..state.soil import SoilState
from ..biogeophys.groundwater import perched_water_table
from ..biogeophys.pond_freezing import add_surface_ice
from ..biogeophys.unresolved_snow import bulk_snow,set_bulk_snow,select_snow,decode_unresolved_snow,prepare_unresolved_snow
from ..biogeophys.phase_change import enthalpy
from ..biogeophys.snow_representation import snow_layer_decision,equilibrate_snow_collapse,SnowCollapseEquilibrium
from ..biogeophys.perched_drainage import perched_drainage,PerchedDrainage
from ..biogeophys.canopy_hydrology import intercept_precipitation, InterceptionResult
from ..biogeophys.canopy_energy import update_canopy_water
from ..biogeophys.surface_water import infiltration_capacity,route_surface_water,SurfaceRouting,topmodel_saturated_fraction
from ..biogeophys.snow import snow_step,SnowStep
from ..biogeophys.snow_area import covered_snow_step
from ..biogeophys.snow_layers import layered_snow_step,LayeredSnowStep
from ..biogeophys.aquifer import aquifer_step,AquiferStep
from ..biogeophys.soil_domain import layer_count,hydrologic_grid,hydrologic_parameters
from .groundwater import groundwater_pre_drainage,groundwater_drainage,GroundwaterStep
from ..biogeophys.soil_thermal import thermal_properties
from .soil_column import SoilBoundary,soil_column_step,SoilColumnOutput


class WaterCycleBoundary(NamedTuple):
    rain: jax.Array
    snow: jax.Array
    air_temperature: jax.Array
    wind: jax.Array
    canopy_wet_evaporation: jax.Array  # mm/s; excludes plant transpiration
    soil_evaporation: jax.Array
    transpiration: jax.Array
    soil_heat: jax.Array  # nonadvective net W/m2, excludes snow basal exchange
    snow_heat: jax.Array  # net W/m2 into snow; bypasses to ground if snow-free
    bottom_heat: jax.Array
    canopy_temperature: jax.Array | None = None  # required when wet evaporation/dew is nonzero
    surface_evaporation: jax.Array = 0.  # pond evaporation/dew
    snow_sublimation: jax.Array = 0.  # snow vapor flux, signed; latent heat already in snow_heat
    surface_heat: jax.Array = 0.  # pond heat, W/m2, after basal exchange and latent heat
    vapor_temperature: jax.Array | None = None  # pond, or shared snow/pond transport temperature
    snow_vapor_temperature: jax.Array | None = None  # optional distinct fractional snow temperature
    snow_layer_heat: jax.Array | None = None  # included in snow_heat, prepared thermal layers, per column W/m2


class ColumnCanopyWater(NamedTuple):
    initial: CanopyWater  # aggregate checkpoint store
    patches: CanopyWater  # updated patch-local canopy stores
    state: CanopyWater  # updated aggregate store
    interception: InterceptionResult
    wet_evaporation: jax.Array
    valid: jax.Array


def column_canopy_water(initial, interception, wet_evaporation, temperature, timestep,
                        patch_weight):
    """Use patch interception and converged canopy wet fluxes once."""
    weight = jnp.asarray(patch_weight)
    if (weight.ndim != 1 or jnp.ndim(timestep) != 0
            or any(jnp.shape(x) != weight.shape for x in
                   (*jax.tree.leaves(initial), *jax.tree.leaves(interception),
                    wet_evaporation, temperature))):
        raise ValueError('one canopy store and flux payload per patch required')
    active = weight > 0.
    def reduce(value):
        return jnp.sum(weight * jnp.where(active, value, 0.))

    liquid = jnp.where(active, interception.state.liquid, 0.)
    snow = jnp.where(active, interception.state.snow, 0.)
    wet = jnp.where(active, wet_evaporation, 0.)
    patches = update_canopy_water(liquid, snow, wet, timestep,
                                  jnp.where(active, temperature, 273.15))
    residual = patches.liquid + patches.snow - liquid - snow + timestep * wet
    valid = (jnp.all(jnp.isfinite(weight) & (weight >= 0.))
             & (jnp.abs(jnp.sum(weight) - 1.) < 1e-12)
             & jnp.isfinite(timestep) & (timestep > 0.)
             & jnp.all(~active | (interception.valid & jnp.isfinite(temperature)
                 & jnp.isfinite(residual) & (jnp.abs(residual) < 1e-9))))
    aggregate = jax.tree.map(reduce, interception)._replace(valid=valid)
    return ColumnCanopyWater(jax.tree.map(reduce, initial), patches,
                            jax.tree.map(reduce, patches), aggregate, reduce(wet), valid)


class WaterCycleOutput(NamedTuple):
    state: WaterCycleState
    interception: InterceptionResult
    snow: SnowStep | LayeredSnowStep
    surface: SurfaceRouting
    soil: SoilColumnOutput
    aquifer: AquiferStep | GroundwaterStep
    runoff: jax.Array
    water_residual: jax.Array
    valid: jax.Array
    perched: PerchedDrainage | None = None
    saturation_surface: SurfaceRouting | None = None
    unresolved_surface: SurfaceRouting | None = None
    unresolved_snow_mask: jax.Array | None = None
    snow_collapse: SnowCollapseEquilibrium | None = None
    collapse_surface: SurfaceRouting | None = None
    topology_surface: SurfaceRouting | None = None  # post-root source topology excess, no reinfiltration
    pre_drainage: WaterCycleState | None = None  # complete topology before selected source groundwater drainage
    drainage_surface: SurfaceRouting | None = None
    non_aquifer: object = None
    source_energy_change: jax.Array = 0.  # J/m2, held-temperature water redistribution/import
    ice_runoff: jax.Array = 0.  # mm/s, separate solid export
    non_aquifer_prepared: object = None  # held before external topology, if selected
    record_surface_runoff: object = None  # accepted interval mean, not its last substep
    source_record: object = None  # source-length deferred-drainage receipt


def total_water(state):
    snow=jnp.sum(state.snow.water,axis=-1) if isinstance(state.snow,SnowLayers) else state.snow.water
    return (jnp.sum(state.soil.liquid+state.soil.ice,axis=-1)+state.canopy.liquid+state.canopy.snow
            +state.surface.water+snow+state.aquifer.water)


def water_cycle_step(grid,state,hydraulics,thermal,boundary: WaterCycleBoundary,
                      root_fractions,closing_suction,opening_suction,exposed_lai,exposed_sai,
                      timestep,interception_parameters,aquifer_parameters,*,
                      maximum_ponding=2.,saturated_fraction=0.,ice_exponent=6.,
                      phase_change_model=None,interception_model='clm5',groundwater=False,
                      snow_compaction=None,snow_layer_depth=.05,snow_remap_layers=True,hydrologic_layers=None,bedrock=None,
                      hydrologic_bottom=None,equilibrium_flow=False,perched_parameters=None,saturation_excess=False,groundwater_parameters=None,pond_freezing=False,snow_fraction=None,unresolved_snow_mask=None,snow_minimum_layer_depth=None,canopy_fraction=None,root_distribution=None,defer_groundwater_drainage=False,non_aquifer_parameters=None,defer_non_aquifer_drainage=False,
                      canopy_water=None,topmodel_parameters=None,redistribute_soil_deficit=False):
    """Interception -> bulk snow -> pond/runoff -> soil -> deep aquifer.

    Proposed stores are a transaction: accept none unless the final valid flag
    passes. Evaporation/plant demand must agree with the energy calculation
    using the intercepted stores. Optional canopy_fraction makes LAI/SAI
    local vegetation areas while stores, throughfall and imposed vapor losses
    remain per column area. Impossible demand, pore expansion and an
    aquifer rising into soil fail explicitly. groundwater=True adds a CH/Darcy
    bottom pressure boundary with signed capillary exchange; the default keeps
    the free-drainage regression path. SnowLayers enables layered snow.
    A canopy_water receipt supplies patch-resolved interception and wet fluxes
    already reduced for this column, so interception is skipped here.
    Optional perched_parameters applies source non-hillslope lateral drainage
    after the column advance. runoff includes surface plus perched drainage;
    soil holds the pre-drainage column result, state holds the final stores.
    saturation_excess routes soil surface returns through saturation_surface
    after infiltration, without reinfiltrating them in the same step. runoff
    includes this additional overflow; state.surface is the final pond.
    groundwater_parameters selects the source moisture-form water-table
    boundary, table update and saturated baseflow path. It automatically
    enables saturation routing and supplies the shared ice exponent. The
    selected path completes local snow/collapse/unresolved topology before
    baseflow. pre_drainage retains those stores and the charged aquifer;
    drainage_surface routes groundwater excess after that boundary. External
    source snow topology and adaptive record scheduling require their own
    staging before this can be a full host reaction boundary. The
    older groundwater boolean and aquifer_parameters select the legacy path
    only when groundwater_parameters is absent.
    An explicit unresolved_snow_mask enables the shared top-soil ice reservoir
    under CH phase, including positive diagnosed snow area. Rain bypasses this
    reservoir; snowfall and signed vapor carry their phase enthalpy explicitly.
    It uses the existing snow store;
    returned snow melt and final post-equilibration melt go to surface routing.
    snow_minimum_layer_depth additionally applies source pack-collapse rules
    after the physical advance. Liquid/heat enter top soil, with joint pore
    and phase equilibrium; excess and melt return through collapse_surface.
    Intermediate outputs are stages, not additional physical mass pools.
    defer_groundwater_drainage is reserved for an external topology wrapper:
    it returns a recharge-only proposal whose aquifer.drainage is None. That
    wrapper must complete drainage and recheck journals before record commit.
    defer_non_aquifer_drainage similarly holds its diagnosed tables and
    effective porosity for external source topology; aquifer.drainage remains
    None until finish_non_aquifer_land completes the proposal.
    non_aquifer_parameters selects the pointwise non-hillslope source path:
    impermeable hydrologic bottom, held table diagnosis before local topology,
    then perched/lateral drainage. Bedrock must coincide with the hydrologic
    prefix bottom. Aquifer mass stays fixed, excess liquid stays in h2osfc,
    and source energy/solid export receipts are explicit. The external source
    topology wrapper must defer this stage separately before enabling it.
    """
    if snow_minimum_layer_depth is not None and unresolved_snow_mask is None:
        raise ValueError('source snow collapse requires explicit unresolved classification and CH phase')
    if defer_groundwater_drainage and groundwater_parameters is None:
        raise ValueError('deferred drainage requires explicit source groundwater parameters')
    if defer_non_aquifer_drainage and non_aquifer_parameters is None:
        raise ValueError('deferred non-aquifer drainage requires explicit parameters')
    h=layer_count(grid,hydrologic_layers);hg=hydrologic_grid(grid,h)
    hp=hydrologic_parameters(hydraulics,grid,h)
    if non_aquifer_parameters is not None:
        if groundwater_parameters is not None or defer_groundwater_drainage or equilibrium_flow or hydrologic_bottom not in (None,'impermeable'):
            raise ValueError('non-aquifer source mode requires impermeable lower boundary and no aquifer exchange')
        if perched_parameters is None:raise ValueError('non-aquifer source mode requires explicit perched parameters')
        hydrologic_bottom='impermeable'
        saturation_excess=True
        ice_exponent=non_aquifer_parameters.ice_exponent
    if groundwater_parameters is not None:
        if equilibrium_flow or hydrologic_bottom not in (None,'water_table'):
            raise ValueError('source groundwater requires moisture-form water_table boundary')
        saturation_excess=True
        ice_exponent=groundwater_parameters.ice_exponent
        hydrologic_bottom='water_table'
    bottom=hydrologic_bottom
    if bottom is None:bottom='impermeable' if h<grid.centers.shape[0] else ('aquifer' if groundwater else 'free_drainage')
    if canopy_water is None:
        interception=intercept_precipitation(state.canopy,boundary.rain,boundary.snow,
            boundary.air_temperature,boundary.wind,exposed_lai,exposed_sai,timestep,
            interception_parameters,model=interception_model,canopy_fraction=canopy_fraction)
        canopy=update_canopy_water(interception.state.liquid,interception.state.snow,
            boundary.canopy_wet_evaporation,timestep,
            boundary.air_temperature if boundary.canopy_temperature is None else boundary.canopy_temperature)
        canopy_valid = ((boundary.canopy_wet_evaporation == 0.) if boundary.canopy_temperature is None
                        else jnp.isfinite(boundary.canopy_temperature))
    else:
        interception = canopy_water.interception
        canopy = canopy_water.state
        canopy_valid = (canopy_water.valid
            & (jnp.abs(state.canopy.liquid - canopy_water.initial.liquid) < 1e-9)
            & (jnp.abs(state.canopy.snow - canopy_water.initial.snow) < 1e-9)
            & (jnp.abs(boundary.canopy_wet_evaporation - canopy_water.wet_evaporation) < 1e-12))
    canopy_residual=(canopy.liquid+canopy.snow-interception.state.liquid-interception.state.snow
                      +timestep*boundary.canopy_wet_evaporation)
    unresolved=None
    snow_input=state.snow
    unresolved_valid=True
    unresolved_heat=0.
    unresolved_vapor=0.
    resolved_fraction=snow_fraction
    resolved_snowfall=interception.snow_throughfall
    resolved_heat=boundary.snow_heat
    resolved_vapor=boundary.snow_sublimation
    if unresolved_snow_mask is not None:
        if phase_change_model!='clapp_hornberger' or snow_fraction is None:
            raise ValueError('unresolved snow requires CH phase and explicit snow fraction')
        mask=jnp.asarray(unresolved_snow_mask,dtype=bool)
        unresolved=bulk_snow(select_snow(state.snow,mask))
        snow_input=select_snow(state.snow,~mask)
        tv=boundary.snow_vapor_temperature
        if tv is None:tv=boundary.vapor_temperature
        if tv is None:tv=state.soil.temperature[...,0]
        supplied=prepare_unresolved_snow(unresolved,jnp.where(mask,interception.snow_throughfall,0.),
            boundary.air_temperature,boundary.wind,jnp.where(mask,boundary.snow_sublimation,0.),tv,timestep)
        unresolved=supplied.state
        unresolved_valid=supplied.valid
        unresolved_heat=jnp.where(mask,boundary.snow_heat,0.)+supplied.soil_heat_adjustment
        unresolved_vapor=supplied.vapor_enthalpy
        resolved_fraction=jnp.where(mask,0.,snow_fraction)
        resolved_snowfall=jnp.where(mask,0.,interception.snow_throughfall)
        resolved_heat=jnp.where(mask,0.,boundary.snow_heat)
        resolved_vapor=jnp.where(mask,0.,boundary.snow_sublimation)
    snow_options=dict(wind=boundary.wind,sublimation=resolved_vapor,
        vapor_temperature=boundary.vapor_temperature if boundary.snow_vapor_temperature is None else boundary.snow_vapor_temperature,compaction=snow_compaction)
    snow_function=snow_step
    if isinstance(state.snow,SnowLayers):
        snow_function=layered_snow_step
        snow_options['remap_layers']=snow_remap_layers
        snow_options['target_layer_depth']=snow_layer_depth
        if boundary.snow_layer_heat is not None:
            layer_heat=jnp.asarray(boundary.snow_layer_heat)
            if unresolved_snow_mask is not None:
                layer_heat=jnp.where(jnp.asarray(unresolved_snow_mask)[...,None],0.,layer_heat)
            snow_options['layer_heat']=layer_heat
    elif boundary.snow_layer_heat is not None:
        raise ValueError('distributed snow heat requires SnowLayers')
    if snow_fraction is None:
        snow=snow_function(snow_input,interception.rain_throughfall,resolved_snowfall,
            boundary.air_temperature,state.soil.temperature[...,0],resolved_heat,timestep,**snow_options)
    else:
        snow_options.pop('target_layer_depth',None)
        snow=covered_snow_step(snow_input,resolved_fraction,interception.rain_throughfall,resolved_snowfall,
            boundary.air_temperature,state.soil.temperature[...,0],resolved_heat,timestep,
            target_layer_depth=snow_layer_depth,**snow_options)
    topmodel_valid = True
    if topmodel_parameters is not None:
        fmax, fover = topmodel_parameters
        depth = state.aquifer.water_table_depth
        hydro_soil = SoilState(*(x[..., :h] for x in state.soil))
        table = perched_water_table(hg, hydro_soil, hp.porosity, depth)
        saturated_fraction = topmodel_saturated_fraction(
            fmax, fover, depth, table.perched_depth, table.frost_depth)
        topmodel_valid = (table.valid & jnp.isfinite(fmax) & (fmax >= 0.) & (fmax <= 1.)
                          & jnp.isfinite(fover) & (fover >= 0.))
    ice_fraction=state.soil.ice[...,:h]/(917.*hg.thickness*hp.porosity)
    capacity,capacity_valid=infiltration_capacity(hp.saturated_conductivity,ice_fraction,
                                                 saturated_fraction,ice_exponent)
    capacity_valid &= topmodel_valid
    surface=route_surface_water(state.surface,snow.drainage,snow.drainage_temperature,capacity,
                                 timestep,maximum_ponding,evaporation=boundary.surface_evaporation,
                                 heat_flux=boundary.surface_heat,
                                 evaporation_temperature=boundary.vapor_temperature,freeze=pond_freezing,
                                 saturated_runoff_fraction=(
                                     saturated_fraction if topmodel_parameters is not None else None))
    soil_boundary=SoilBoundary(surface.infiltration,boundary.soil_evaporation,boundary.transpiration,
        boundary.soil_heat+snow.ground_heat+unresolved_heat,boundary.bottom_heat,jnp.where(surface.infiltration>0.,surface.water_temperature,273.15) if pond_freezing else surface.water_temperature,state.aquifer.temperature)
    soil=soil_column_step(grid,state.soil,hydraulics,thermal,soil_boundary,root_fractions,
        closing_suction,opening_suction,timestep,phase_change_model=phase_change_model,ice_exponent=ice_exponent,
        bottom=bottom,water_table_depth=state.aquifer.water_table_depth,hydrologic_layers=h,bedrock=bedrock,
        equilibrium_water_table=state.aquifer.water_table_depth if equilibrium_flow else None,
        saturation_excess=saturation_excess,
        redistribute_deficit=redistribute_soil_deficit or non_aquifer_parameters is not None,
        unresolved_snow=unresolved,root_distribution=root_distribution)
    if non_aquifer_parameters is not None:
        from .non_aquifer_drainage import prepare_non_aquifer_drainage
        hydro=SoilState(*(x[...,:h] for x in soil.state))
        effective=jnp.maximum(0.,hp.porosity-hydro.ice/(917.*hg.thickness))
        non_aquifer_prepared=prepare_non_aquifer_drainage(hg,hydro,hp,state.aquifer.water_table_depth,
            non_aquifer_parameters.bedrock_index,effective)
        final_soil=soil.state
    elif groundwater_parameters is None:
        aquifer=aquifer_step(state.aquifer,soil.water.interface_flux[...,-1],state.soil.temperature[...,h-1],
                             timestep,aquifer_parameters)
        final_soil=soil.state
    else:
        prepared=groundwater_pre_drainage(hg,SoilState(*(x[...,:h] for x in state.soil)),
            SoilState(*(x[...,:h] for x in soil.state)),soil.water,state.aquifer,hp,
            timestep,groundwater_parameters)
        final_soil=soil.state
    perched=None
    lateral=0.
    perched_valid=True
    if perched_parameters is not None and groundwater_parameters is None and non_aquifer_parameters is None:
        hydro_state=SoilState(*(v[...,:h] for v in final_soil))
        table=perched_water_table(hg,hydro_state,hp.porosity,aquifer.state.water_table_depth)
        perched=perched_drainage(hg,hydro_state,hp,table.frost_depth,table.perched_depth,
            *perched_parameters,timestep)
        final_soil=final_soil._replace(liquid=final_soil.liquid.at[...,:h].set(perched.state.liquid))
        lateral=perched.drainage
        perched_valid=table.valid&perched.valid
    final_surface=surface.state
    saturation_surface=None
    excess_runoff=0.
    excess_valid=True
    if saturation_excess or unresolved_snow_mask is not None:
        excess_mass=0.
        excess_energy=0.
        if saturation_excess:
            excess_mass=soil.saturation.surface_water
            excess_energy=soil.saturation.surface_enthalpy
        if unresolved_snow_mask is not None:
            excess_mass=excess_mass+soil.snow_melt
        incoming_temperature=273.15+excess_energy/(4188.*jnp.where(excess_mass>0.,excess_mass,1.))
        saturation_surface=route_surface_water(surface.state,excess_mass/timestep,
            incoming_temperature,0.,timestep,maximum_ponding,freeze=pond_freezing)
        final_surface=saturation_surface.state
        excess_runoff=saturation_surface.runoff
        excess_valid=saturation_surface.valid
    final_snow=snow.state
    if unresolved_snow_mask is not None:
        final_snow=set_bulk_snow(final_snow,soil.unresolved_snow,mask)
    freeze_valid=True
    if pond_freezing:
        frozen=surface.frozen_water
        frozen_energy=surface.frozen_enthalpy
        if saturation_surface is not None:
            frozen=frozen+saturation_surface.frozen_water
            frozen_energy=frozen_energy+saturation_surface.frozen_enthalpy
        final_snow,freeze_valid=add_surface_ice(final_snow,frozen,frozen_energy)
    collapse=None
    collapse_surface=None
    collapse_mask=False
    collapse_valid=True
    collapse_melt=0.
    if snow_minimum_layer_depth is not None:
        packed=bulk_snow(final_snow)
        fraction=jnp.asarray(snow_fraction)
        covered_depth=packed.depth/jnp.where(fraction>0.,fraction,1.)
        decision=snow_layer_decision(jnp.where(mask,0,1),packed.water,fraction,
            covered_depth,snow_minimum_layer_depth)
        collapse_mask=decision.collapse
        props=thermal_properties(grid,final_soil.temperature,final_soil.liquid,final_soil.ice,
            hp.porosity,thermal,hydrologic_layers=h,bedrock=bedrock)
        dry=props.heat_capacity[...,0]-4188.*final_soil.liquid[...,0]-2117.27*final_soil.ice[...,0]
        collapse=equilibrate_snow_collapse(final_snow,final_soil,dry,collapse_mask,
            hp.porosity[...,0],grid.thickness[0],hp.saturated_suction[...,0],hp.exponent[...,0])
        final_soil=collapse.soil
        final_snow=collapse.snow
        collapse_melt=collapse.equilibrium.phase.meltwater
        excess=collapse.equilibrium.excess_water+collapse_melt
        export_t=273.15+collapse.equilibrium.excess_enthalpy/(4188.*jnp.where(excess>0.,excess,1.))
        collapse_surface=route_surface_water(final_surface,excess/timestep,export_t,
            0.,timestep,maximum_ponding,freeze=pond_freezing)
        final_surface=collapse_surface.state
        excess_runoff=excess_runoff+collapse_surface.runoff
        if pond_freezing:
            final_snow,added_valid=add_surface_ice(final_snow,
                collapse_surface.frozen_water,collapse_surface.frozen_enthalpy)
            freeze_valid &= added_valid
        collapse_valid=decision.valid&props.valid&collapse.valid&collapse_surface.valid
    unresolved_surface=None
    post_melt=0.
    final_unresolved=None
    if unresolved_snow_mask is not None:
        packed=bulk_snow(final_snow)
        final_unresolved=(mask|collapse_mask|(jnp.asarray(snow_fraction)==0.))&(packed.water>0.)
        retained=jnp.where(final_unresolved,packed.water,0.)
        retained_energy=jnp.where(final_unresolved,packed.enthalpy,0.)
        props=thermal_properties(grid,final_soil.temperature,final_soil.liquid,final_soil.ice,
            hp.porosity,thermal,hydrologic_layers=h,bedrock=bedrock)
        dry=props.heat_capacity[...,0]-4188.*final_soil.liquid[...,0]-2117.27*final_soil.ice[...,0]
        top_energy=enthalpy(final_soil.temperature[...,0],final_soil.liquid[...,0],final_soil.ice[...,0],dry)
        phase=decode_unresolved_snow(final_soil.liquid[...,0]+final_soil.ice[...,0],retained,
            top_energy+retained_energy,dry,hp.porosity[...,0],grid.thickness[0],
            hp.saturated_suction[...,0],hp.exponent[...,0])
        final_soil=final_soil._replace(
            temperature=final_soil.temperature.at[...,0].set(jnp.where(final_unresolved,phase.temperature,final_soil.temperature[...,0])),
            liquid=final_soil.liquid.at[...,0].set(jnp.where(final_unresolved,phase.liquid,final_soil.liquid[...,0])),
            ice=final_soil.ice.at[...,0].set(jnp.where(final_unresolved,phase.ice,final_soil.ice[...,0])))
        post_melt=jnp.where(final_unresolved,phase.meltwater,0.)
        packed=packed._replace(water=phase.snow_ice,enthalpy=phase.snow_enthalpy,
            depth=packed.depth*phase.snow_ice/jnp.where(packed.water>0.,packed.water,1.))
        final_snow=set_bulk_snow(final_snow,packed,final_unresolved)
        unresolved_surface=route_surface_water(final_surface,post_melt/timestep,273.15,
            0.,timestep,maximum_ponding)
        final_surface=unresolved_surface.state
        excess_runoff=excess_runoff+unresolved_surface.runoff
        final_props=thermal_properties(grid,final_soil.temperature,final_soil.liquid,final_soil.ice,
            hp.porosity,thermal,hydrologic_layers=h,bedrock=bedrock)
        unresolved_valid &= (jnp.where(final_unresolved,phase.valid,True)&final_props.valid&unresolved_surface.valid)
        final_unresolved=final_unresolved&(bulk_snow(final_snow).water>0.)
        extra=soil.snow_melt+post_melt+collapse_melt
        old_drain=snow.drainage
        drainage=old_drain+extra/timestep
        drain_t=jnp.where(drainage>0.,273.15+old_drain*(snow.drainage_temperature-273.15)/jnp.where(drainage>0.,drainage,1.),snow.drainage_temperature)
        snow=snow._replace(drainage=drainage,drainage_temperature=drain_t,
            vapor_enthalpy=snow.vapor_enthalpy+unresolved_vapor)
    pre_drainage=None
    drainage_surface=None
    if groundwater_parameters is not None and not defer_groundwater_drainage:
        # Source HydrologyNoDrainage completes snow/soil topology before
        # EcosystemDynamicsPreDrainage; Drainage follows that BGC call.
        pre_drainage=WaterCycleState(final_soil,canopy,final_surface,final_snow,prepared.aquifer)
        prepared=prepared._replace(soil=SoilState(*(x[...,:h] for x in final_soil)))
        props=thermal_properties(grid,final_soil.temperature,final_soil.liquid,final_soil.ice,
            hp.porosity,thermal,hydrologic_layers=h,bedrock=bedrock)
        dry=props.heat_capacity[...,:h]-4188.*final_soil.liquid[...,:h]-2117.27*final_soil.ice[...,:h]
        aquifer=groundwater_drainage(hg,prepared,hp,dry,timestep,groundwater_parameters,phase_model=phase_change_model)
        final_soil=SoilState(*(original.at[...,:h].set(updated)
            for original,updated in zip(final_soil,aquifer.soil)))
        if perched_parameters is not None:
            hydro_state=SoilState(*(v[...,:h] for v in final_soil))
            table=perched_water_table(hg,hydro_state,hp.porosity,aquifer.state.water_table_depth)
            perched=perched_drainage(hg,hydro_state,hp,table.frost_depth,table.perched_depth,
                *perched_parameters,timestep)
            final_soil=final_soil._replace(liquid=final_soil.liquid.at[...,:h].set(perched.state.liquid))
            lateral=perched.drainage
            perched_valid=table.valid&perched.valid
        mass=aquifer.surface_water
        incoming_temperature=273.15+aquifer.surface_enthalpy/(4188.*jnp.where(mass>0.,mass,1.))
        drainage_surface=route_surface_water(final_surface,mass/timestep,incoming_temperature,
            0.,timestep,maximum_ponding,freeze=pond_freezing)
        final_surface=drainage_surface.state
        excess_runoff=excess_runoff+drainage_surface.runoff
        excess_valid=excess_valid&props.valid&drainage_surface.valid
        if pond_freezing:
            final_snow,added_valid=add_surface_ice(final_snow,
                drainage_surface.frozen_water,drainage_surface.frozen_enthalpy)
            freeze_valid &= added_valid
    elif groundwater_parameters is not None:
        # A source topology wrapper owns completion; this proposal includes
        # recharge but no baseflow. It cannot be a final source record yet.
        prepared=prepared._replace(soil=SoilState(*(x[...,:h] for x in final_soil)))
        pre_drainage=WaterCycleState(final_soil,canopy,final_surface,final_snow,prepared.aquifer)
        zero=jnp.zeros_like(prepared.aquifer.water)
        aquifer=GroundwaterStep(prepared.aquifer,prepared.soil,zero,zero,zero,zero,
            zero,zero,prepared.valid,prepared.recharge,prepared.table,None,prepared)
    non_aquifer=None;source_energy_change=0.;ice_runoff=0.
    if non_aquifer_parameters is not None and not defer_non_aquifer_drainage:
        from .non_aquifer_drainage import non_aquifer_drainage_step,NonAquiferWaterOutput
        stage=WaterCycleState(SoilState(*(x[...,:h] for x in final_soil)),canopy,final_surface,final_snow,state.aquifer)
        non_aquifer=non_aquifer_drainage_step(hg,stage,hp,non_aquifer_prepared,non_aquifer_parameters,perched_parameters,timestep)
        pre_drainage=WaterCycleState(final_soil,canopy,final_surface,final_snow,non_aquifer.pre_drainage.aquifer)
        final_soil=SoilState(*(original.at[...,:h].set(updated) for original,updated in zip(final_soil,non_aquifer.state.soil)))
        final_surface=non_aquifer.state.surface
        perched=non_aquifer.perched;lateral=perched.drainage
        perched_valid=non_aquifer.valid&(non_aquifer_parameters.bedrock_index==h)
        ice_runoff=non_aquifer.lateral.ice_runoff
        source_energy_change=non_aquifer.source_energy_change
        aquifer=NonAquiferWaterOutput(non_aquifer.state.aquifer,non_aquifer.lateral.drainage,
            non_aquifer.lateral.drainage_enthalpy_flux+non_aquifer.lateral.ice_enthalpy_flux,
            non_aquifer.valid,non_aquifer.lateral)
    elif non_aquifer_parameters is not None:
        from .non_aquifer_drainage import NonAquiferWaterOutput
        table_state=state.aquifer._replace(water_table_depth=non_aquifer_prepared.table.depth)
        zero=jnp.zeros_like(table_state.water)
        aquifer=NonAquiferWaterOutput(table_state,zero,zero,non_aquifer_prepared.valid,None)
        pre_drainage=WaterCycleState(final_soil,canopy,final_surface,final_snow,table_state)
    proposed=WaterCycleState(final_soil,canopy,final_surface,final_snow,aquifer.state)
    losses=(boundary.canopy_wet_evaporation+boundary.soil_evaporation+boundary.transpiration
            +boundary.surface_evaporation+boundary.snow_sublimation
            +surface.runoff+lateral+excess_runoff+aquifer.baseflow+ice_runoff)
    residual=total_water(proposed)-total_water(state)-timestep*(boundary.rain+boundary.snow-losses)
    valid=(collapse_valid&unresolved_valid&freeze_valid&excess_valid&perched_valid&canopy_valid&interception.valid&snow.valid&capacity_valid&surface.valid&soil.valid&aquifer.valid
        &jnp.isfinite(canopy_residual)&(jnp.abs(canopy_residual)<1e-9)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-7))
    if bottom=='aquifer':valid &= jnp.abs(aquifer_parameters.soil_bottom-hg.interfaces[-1])<1e-10
    return WaterCycleOutput(proposed,interception,snow,surface,soil,aquifer,surface.runoff+lateral+excess_runoff,residual,valid,perched,saturation_surface,unresolved_surface,final_unresolved,collapse,collapse_surface,
        pre_drainage=pre_drainage,drainage_surface=drainage_surface,non_aquifer=non_aquifer,
        source_energy_change=source_energy_change,ice_runoff=ice_runoff,
        non_aquifer_prepared=non_aquifer_prepared if non_aquifer_parameters is not None else None)
