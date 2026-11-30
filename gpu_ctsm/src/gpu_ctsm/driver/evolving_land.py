"""Source snow-cover history and pond diagnosis around fractional land advance."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.evolving_land import EvolvingLandState
from ..state.hydrology import SnowLayers
from ..state.snow_cover import SnowCoverState
from ..biogeophys.snow_cover import SnowCoverParameters,update_snow_cover,SnowCoverUpdate
from ..biogeophys.surface_fractions import surface_fractions,transfer_tiny_pond,SurfaceFractions,TinyPondTransfer
from ..biogeophys.canopy_hydrology import intercept_precipitation
from ..biogeophys.snow import new_snow_density
from ..biogeophys.snow_representation import snow_layer_decision,activate_unresolved_snow
from ..biogeophys.soil_thermal import thermal_properties
from ..biogeophys.soil_domain import layer_count,hydrologic_parameters
from ..biogeophys.phase_change import decode_enthalpy,enthalpy
from .fractional_land import fractional_land_step,FractionalSurfaceInputs,FractionalLandOutput
from ..state.snow_optics import EvolvingSnowMemory
from .source_snow_land import source_fractional_land_step
from .water_cycle import total_water
from .land import land_enthalpy
from ..radiation.ground_budget import ground_shortwave_budget
from .ground_radiation import cached_ground_forcing


class EvolvingCoverParameters(NamedTuple):
    micro_sigma: jax.Array  # m, surface microtopography standard deviation
    snow: SnowCoverParameters
    minimum_layer_depth: jax.Array = .010  # m, ordinary-soil source dzmin(1)


class EvolvingLandOutput(NamedTuple):
    state: EvolvingLandState
    land: FractionalLandOutput
    fractions: SurfaceFractions  # used during this step
    cover_update: SnowCoverUpdate
    tiny_transfer: TinyPondTransfer
    water_residual: jax.Array  # mm, including initialization-to-step transfers
    energy_residual: jax.Array  # W/m2
    valid: jax.Array
    shortwave_residual: jax.Array = 0.  # actual tile-weighted minus supplied optical expectation
    source_snow: object = None  # optional post-root source topology/receipt diagnostics
    shortwave_budget: object = None  # separate cached-optical/current-thermal journals
    cached_forcing: object = None  # current geometry applied to held optical clock


def evolving_land_step(grid,state,hydraulics,thermal,forcing,energy_inputs,transfer,physiology,
        root_fractions,closing_suction,opening_suction,timestep,interception_parameters,aquifer_parameters,
        cover_parameters,absorbed_shortwave,emissivity,*,phase_change_model='clapp_hornberger',
        hydrologic_layers=None,bedrock=None,expected_ground_shortwave=None,source_topology_parameters=None,
        ground_budget_policy='strict',cached_snow_fraction=None,cached_radiation=None,
        radiation_validity_policy='strict',patches=None,**land_options):
    """Diagnose source cover, advance fractional stores, carry history forward.

    absorbed_shortwave/emissivity have trailing soil/snow/pond axes and use
    tile area. Their weighted shortwave defines this step's ground forcing;
    the caller's scalar forcing.ground_shortwave is replaced accordingly.
    Canopy shortwave must come from a consistent radiation calculation.
    With mosaic, absorbed_shortwave is per VEGETATED tile area; the bare
    contribution comes from mosaic.bare_absorbed_shortwave. Stores and
    actual forcing still use whole-column area.

    Cover is updated before the physical advance and held through it.
    Integrated snowfall and preceding drainage are history, never mass pools.
    Unresolved snow shares top-soil temperature, including at positive area.
    Layer activation uses source dzmin(1), retaining existing ice enthalpy.
    Source pack collapse follows the physical advance. Within-step events
    and source temperature reset remain separate work.

    Explicit ground_budget_policy='source' requires an independently supplied
    cached optical expectation and cached_snow_fraction. It reports the source
    optical/thermal area exchange without changing heat input or albedos.

    With cached_radiation=CachedRadiationInputs(...), pass absorbed_shortwave
    as None. After cover and activation, held optics supply ground tiles,
    the current snow-layer profile and canopy energy absorption. A mosaic's
    bare absorption is replaced consistently. Physiology/PAR must use the
    same held clock. This path requires the source snow topology backend;
    it does not refresh or commit the radiation clock.
    """
    old=state.land;cover=state.cover;p=cover_parameters
    source_mode=source_topology_parameters is not None
    if patches is not None:
        if source_mode or cached_radiation is not None or land_options.get('mosaic') is not None:
            raise ValueError('patch canopies currently use the snow-free radiation path')
        if getattr(state.auxiliary, 'canopy_water', None) is None:
            raise ValueError('initialize patch canopy water before advancing patch canopies')
        patches = patches._replace(water=state.auxiliary.canopy_water)
    if state.snow_optics is not None and not source_mode:
        raise ValueError('snow optical memory requires source_topology_parameters')
    if source_mode and phase_change_model!='clapp_hornberger':
        raise ValueError('source evolving snow requires clapp_hornberger phase')
    if source_mode and not isinstance(state.snow_optics,EvolvingSnowMemory):
        raise ValueError('initialize EvolvingSnowMemory before selecting source snow topology')
    h=layer_count(grid,hydrologic_layers)
    hp=hydrologic_parameters(hydraulics,grid,h)
    options=dict(hydrologic_layers=h,bedrock=bedrock)
    props=thermal_properties(grid,old.soil.temperature,old.soil.liquid,old.soil.ice,hp.porosity,thermal,**options)
    dry=props.heat_capacity[...,0]-4188.*old.soil.liquid[...,0]-2117.27*old.soil.ice[...,0]
    tiny_flux=jnp.where(old.surface.water<=1e-8,old.surface.water/timestep,0.)
    tiny=transfer_tiny_pond(old.surface,old.soil,tiny_flux,timestep,dry)
    soil=tiny.soil
    phase_valid=True
    if phase_change_model not in (None, 'source_ordered'):
        decoded=decode_enthalpy(soil.liquid[...,0]+soil.ice[...,0],
            enthalpy(soil.temperature[...,0],soil.liquid[...,0],soil.ice[...,0],dry),dry,
            model=phase_change_model,porosity=hp.porosity[...,0],thickness=grid.thickness[0],
            saturated_suction=hp.saturated_suction[...,0],exponent=hp.exponent[...,0])
        soil=soil._replace(temperature=soil.temperature.at[...,0].set(decoded.temperature),
            liquid=soil.liquid.at[...,0].set(decoded.liquid),ice=soil.ice.at[...,0].set(decoded.ice))
        phase_valid=decoded.valid
    prepared=old._replace(soil=soil,surface=tiny.surface)
    layered=isinstance(old.snow,SnowLayers)
    swe=jnp.sum(old.snow.water,axis=-1) if layered else old.snow.water
    column_depth=jnp.sum(old.snow.depth,axis=-1) if layered else old.snow.depth
    old_fraction=cover.flux_fraction
    safe_old=jnp.where(old_fraction>0.,old_fraction,1.)
    geometry_valid=((swe==0.)|(old_fraction>0.)|state.unresolved_snow)
    base=cover._replace(depth=column_depth/safe_old,
        integrated_snow=jnp.maximum(cover.integrated_snow,swe))
    if patches is None:
        interception=intercept_precipitation(prepared.canopy,forcing.rain,forcing.snow,
            forcing.air_temperature,forcing.wind,energy_inputs.exposed_lai,energy_inputs.exposed_sai,
            timestep,interception_parameters,model=land_options.get("interception_model","clm5"),
            canopy_fraction=None if land_options.get("mosaic") is None else land_options["mosaic"].fraction)
        snowfall=interception.snow_throughfall*timestep
    else:
        geometry_valid = geometry_valid & (swe == 0.) & (forcing.snow == 0.)
        snowfall = jnp.zeros_like(swe)
    if phase_change_model == 'source_ordered':
        geometry_valid = geometry_valid & (swe == 0.) & (snowfall == 0.)
    updated=update_snow_cover(base,swe,state.previous_snow_drainage*timestep,snowfall,
        new_snow_density(forcing.air_temperature,forcing.wind),p.snow,allow_unresolved=state.unresolved_snow)
    fractions=surface_fractions(prepared.surface.water,p.micro_sigma,swe+snowfall,
        updated.state.albedo_fraction,updated.state.flux_fraction,timestep)
    fsnow=fractions.snow_flux
    # Host preserves old covered layer thickness when area changes; only new
    # snowfall adds depth in the subsequent physical snow advance.
    scale=jnp.where(old_fraction>0.,fsnow/safe_old,1.)
    prepared=prepared._replace(snow=prepared.snow._replace(
        depth=prepared.snow.depth*(scale[...,None] if layered else scale)))
    f=jnp.stack((fractions.bare_flux,fsnow,fractions.pond),axis=-1)
    if 'snow_minimum_layer_depth' in land_options:
        raise ValueError('minimum snow depth comes from cover_parameters')
    if 'unresolved_snow_mask' in land_options:
        raise ValueError('unresolved snow classification is carried by EvolvingLandState')
    representation_valid=True
    unresolved=jnp.asarray(state.unresolved_snow)
    if phase_change_model=='clapp_hornberger':
        count=jnp.where(unresolved| (swe==0.),0,1)
        decision=snow_layer_decision(count,swe+snowfall,fsnow,updated.state.depth,p.minimum_layer_depth)
        activation=activate_unresolved_snow(prepared.snow,unresolved&decision.activate)
        prepared=prepared._replace(snow=activation.state)
        unresolved=(unresolved|(swe==0.))&~decision.activate
        representation_valid=decision.valid&activation.valid
        land_options=dict(land_options,unresolved_snow_mask=unresolved)
        if not source_mode:land_options['snow_minimum_layer_depth']=p.minimum_layer_depth
    cached=None;cached_valid=True
    if cached_radiation is not None:
        if not source_mode or not layered:
            raise ValueError('cached radiation requires source topology and SnowLayers')
        if absorbed_shortwave is not None or expected_ground_shortwave is not None or cached_snow_fraction is not None:
            raise ValueError('cached radiation supplies tile absorption and optical expectation')
        if 'snow_layer_absorption' in land_options:
            raise ValueError('cached radiation supplies snow_layer_absorption')
        mosaic=land_options.get('mosaic')
        fv=1. if mosaic is None else mosaic.fraction
        # Incoming snow is added by the thermal step. Its first slot must
        # already participate in radiation when this record activates a pack.
        active=(prepared.snow.water>0.)&~unresolved[...,None]
        first=(jnp.arange(prepared.snow.water.shape[-1])==0)
        active=active|(((~unresolved)&(snowfall>0.))[...,None]&first)
        cached=cached_ground_forcing(cached_radiation.clock,cached_radiation.direct,
            cached_radiation.diffuse,fv,f,active,updated.state.depth,
            budget_policy=ground_budget_policy,validity_policy=radiation_validity_policy)
        absorbed_shortwave=cached.vegetated_absorbed
        expected_ground_shortwave=cached.budget.optical_absorbed
        cached_snow_fraction=cached_radiation.clock.ground.snow_fraction
        land_options=dict(land_options,snow_layer_absorption=cached.layers.current_absorbed)
        if mosaic is not None:
            land_options['mosaic']=mosaic._replace(bare_absorbed_shortwave=cached.bare_absorbed)
        response=cached_radiation.clock.response
        canopy_sw=jnp.sum(response.canopy_absorption[...,0,:]*cached_radiation.direct+
            response.canopy_absorption[...,1,:]*cached_radiation.diffuse,axis=-1)
        energy_inputs=energy_inputs._replace(absorbed_shortwave=canopy_sw)
        cached_valid=cached.valid
    elif patches is not None:
        _, _, mosaic, _, _, patch_sw = jax.vmap(patches.prepare)(jnp.arange(patches.weight.size))
        if mosaic is not None:
            fraction = mosaic.fraction[:, None]
            patch_sw = fraction * patch_sw + (1. - fraction) * mosaic.bare_absorbed_shortwave
        absorbed_shortwave = jnp.sum(patches.weight[:, None] *
            jnp.where(patches.weight[:, None] > 0., patch_sw, 0.), axis=0)
    elif absorbed_shortwave is None:
        raise ValueError('supply absorbed_shortwave or cached_radiation')
    local_sw=jnp.asarray(absorbed_shortwave)
    surfaces=FractionalSurfaceInputs(f,local_sw,emissivity)
    column_sw=local_sw
    if land_options.get('mosaic') is not None:
        mosaic=land_options['mosaic'];fv=jnp.asarray(mosaic.fraction)
        column_sw=fv[...,None]*local_sw+(1.-fv[...,None])*mosaic.bare_absorbed_shortwave
    actual_forcing=forcing._replace(ground_shortwave=jnp.sum(f*column_sw,axis=-1))
    if ground_budget_policy=='source' and expected_ground_shortwave is None:
        raise ValueError('source ground budget requires expected_ground_shortwave')
    sw_budget=ground_shortwave_budget(column_sw,f,
        actual_forcing.ground_shortwave if expected_ground_shortwave is None else expected_ground_shortwave,
        policy=ground_budget_policy,cached_snow_fraction=cached_snow_fraction)
    optical_residual=sw_budget.optical_difference
    optical_valid=sw_budget.valid&cached_valid
    source_snow=None
    snow_memory=state.snow_optics
    step=fractional_land_step
    if source_mode:
        step=source_fractional_land_step
        land_options=dict(land_options,snow_memory=state.snow_optics.optics,
            topology_parameters=source_topology_parameters)
        representation_valid=representation_valid&jnp.all(jnp.abs(
            jnp.asarray(source_topology_parameters.minimum_depth)[...,0]-p.minimum_layer_depth)<1e-12)
    elif patches is not None:
        land_options = dict(land_options, patches=patches)
    result=step(grid,prepared,hydraulics,thermal,actual_forcing,energy_inputs,
        transfer,physiology,root_fractions,closing_suction,opening_suction,timestep,
        interception_parameters,aquifer_parameters,surfaces,phase_change_model=phase_change_model,
        **options,**land_options)
    if source_mode:
        source_snow=result
        phase=result.topology.state
        total=phase.liquid+phase.ice
        fraction=jnp.where(phase.active,phase.liquid/jnp.where(total>0,total,1.),0.)
        snow_memory=EvolvingSnowMemory(result.memory,phase.temperature,fraction,phase.active)
        result=result.land
    final_swe=jnp.sum(result.state.snow.water,axis=-1) if layered else result.state.snow.water
    final_depth=jnp.sum(result.state.snow.depth,axis=-1) if layered else result.state.snow.depth
    frozen=result.water.surface.frozen_water
    if result.water.saturation_surface is not None:frozen=frozen+result.water.saturation_surface.frozen_water
    if result.water.collapse_surface is not None:frozen=frozen+result.water.collapse_surface.frozen_water
    if result.water.drainage_surface is not None:frozen=frozen+result.water.drainage_surface.frozen_water
    final_cover=SnowCoverState(jnp.where(final_swe>0.,fractions.snow_albedo,0.),
        jnp.where(final_swe>0.,fsnow,0.),jnp.where(final_swe>0.,final_depth/jnp.where(fsnow>0.,fsnow,1.),0.),
        jnp.where(final_swe>0.,updated.state.integrated_snow+frozen,0.))
    resolved_fraction=jnp.where(unresolved,0.,fsnow)
    snow_drain=jnp.maximum(result.water.snow.drainage-(1.-resolved_fraction)*result.water.interception.rain_throughfall,0.)
    no_layers=(jnp.zeros_like(jnp.asarray(state.unresolved_snow),dtype=bool)
        if result.water.unresolved_snow_mask is None else result.water.unresolved_snow_mask)
    auxiliary = state.auxiliary
    if result.patch_water is not None:
        auxiliary = auxiliary._replace(canopy_water=result.patch_water.patches)
    final=EvolvingLandState(result.state,final_cover,snow_drain,no_layers,
                            auxiliary,snow_memory)
    water_budget=result.water.water_residual+total_water(prepared)-total_water(old)
    energy_budget=(land_enthalpy(grid,result.state,hp.porosity,thermal,**options)
        -land_enthalpy(grid,old,hp.porosity,thermal,**options))/timestep-result.energy_input+result.energy_output
    valid=(optical_valid&representation_valid&result.valid&props.valid&tiny.valid&phase_valid&geometry_valid&updated.valid&fractions.valid
        &jnp.isfinite(state.previous_snow_drainage)&(state.previous_snow_drainage>=0.)
        &jnp.isfinite(cover.depth)&(cover.depth>=0.)
        &jnp.isfinite(cover.integrated_snow)&(cover.integrated_snow>=0.)
        &((final_swe==0.)|(fsnow>0.)|no_layers)
        &jnp.isfinite(water_budget)&(jnp.abs(water_budget)<1e-8)
        &jnp.isfinite(energy_budget)&(jnp.abs(energy_budget)<1e-4))
    return EvolvingLandOutput(final,result,fractions,updated,tiny,water_budget,energy_budget,valid,optical_residual,source_snow,sw_budget,cached)
