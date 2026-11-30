"""Soil-column water/heat advance with optional equilibrium freeze–thaw.

This is a soil subsystem, not the full CTSM land step. Ground fluxes are inputs;
canopy, interception, runoff, snow and groundwater routing live in separate drivers.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp

from ..state.soil import SoilState
from ..state.hydrology import SnowState
from ..biogeophys.saturation import redistribute_saturation,SaturationRedistribution
from ..biogeophys.soil_hydraulics import root_uptake,RootUptake,hydraulics_valid
from ..biogeophys.root_profiles import consume_root_distribution
from ..biogeophys.soil_water import matric_suction,richards_step,SoilWaterStep
from ..biogeophys.soil_thermal import (
    thermal_properties, heat_diffusion_step, source_soil_heat_step, SoilHeatStep,
)
from ..biogeophys.leaf import saturation_specific_humidity


class SoilBoundary(NamedTuple):
    infiltration: jax.Array  # mm/s AFTER canopy interception and runoff
    evaporation: jax.Array  # signed mm/s, positive soil water loss
    transpiration: jax.Array  # mm/s demanded by plant roots
    surface_heat: jax.Array  # W/m2, net non-advective energy into soil
    bottom_heat: jax.Array  # W/m2, positive down OUT of column
    infiltration_temperature: jax.Array  # K, liquid input enthalpy
    bottom_water_temperature: jax.Array  # K, needed if prescribed upward bottom water


class SoilColumnOutput(NamedTuple):
    state: SoilState  # proposed; accept only if valid
    water: SoilWaterStep
    heat: SoilHeatStep
    roots: RootUptake
    advective_heat_flux: jax.Array  # W/m2, N+1 faces, down positive
    energy_residual: jax.Array  # W/m2, includes advected water sensible enthalpy
    valid: jax.Array
    saturation: SaturationRedistribution | None = None
    unresolved_snow: SnowState | None = None
    snow_melt: jax.Array = 0.  # mm returned to surface after heat


def explicit_soil_state(grid,porosity,temperature,saturation,*,hydrologic_layers=None):
    """Construct soil-only state from user-chosen T/saturation; no hidden defaults.

    Does not initialize vegetation, snow, aquifer or imply historical cold-start
    parity. The driver will reject nonphysical state or unsupported freezing.
    """
    from ..biogeophys.soil_domain import extend_layers,thermal_field
    porosity=extend_layers(porosity,grid,hydrologic_layers)
    saturation=thermal_field(saturation,grid,hydrologic_layers)
    t,porosity,saturation=jnp.broadcast_arrays(temperature,porosity,saturation)
    water=1000.*grid.thickness*porosity*saturation
    t=jnp.broadcast_to(t,water.shape)
    return SoilState(t,water,jnp.zeros_like(water))


def soil_column_step(grid,state,hydraulics,thermal,boundary: SoilBoundary,
                     root_fractions,closing_suction,opening_suction,timestep,*,
                     bottom=None,bottom_water_flux=0.,max_water_iterations=40,implicit_fraction=.5,
                     phase_change_model=None,ice_exponent=6.,water_table_depth=None,
                     hydrologic_layers=None,bedrock=None,equilibrium_water_table=None,saturation_excess=False,redistribute_deficit=False,unresolved_snow=None,root_distribution=None):
    """Liquid flow on a hydrologic prefix, heat on the complete thermal grid.

    Dry layers below hydrologic_layers use the local bedrock heat properties.
    Their default water boundary is impermeable; an explicitly supplied bottom
    option overrides it. Advection exits at the hydrologic bottom, while bottom
    conductive heat exits at the thermal bottom. All capacities are physical.
    Accept only valid proposals; extraction and phase pore failures propagate.
    saturation_excess enables bottom-up liquid redistribution and explicit
    surface water/enthalpy exports. water contains the raw pre-redistribution
    solve; state contains the final stores. The caller must route surface
    exports and include them in its budgets.
    """
    from ..biogeophys.soil_domain import (layer_count,hydrologic_grid,hydrologic_parameters,
        take_hydrologic,extend_layers)
    if unresolved_snow is not None and phase_change_model!='clapp_hornberger':
        raise ValueError('unresolved snow routing requires CH soil phase')
    h=layer_count(grid,hydrologic_layers)
    hg=hydrologic_grid(grid,h);params=hydrologic_parameters(hydraulics,grid,h)
    liquid=state.liquid[...,:h];ice=state.ice[...,:h];temperature=state.temperature[...,:h]
    roots_profile=take_hydrologic(root_fractions,grid,h) if root_distribution is None else None
    bottom=('impermeable' if h<grid.centers.shape[0] else 'free_drainage') if bottom is None else bottom
    supplied_roots=jnp.asarray(root_fractions if root_distribution is None else root_distribution.fractions)
    if root_distribution is None:
        roots=root_uptake(matric_suction(liquid,hg,params),temperature,liquid/(1000.*hg.thickness),
            params.porosity,roots_profile,boundary.transpiration,closing_suction,opening_suction,
            effective_porosity=None if phase_change_model is None else params.porosity-ice/(917.*hg.thickness))
    else:
        root_distribution=root_distribution._replace(fractions=take_hydrologic(root_distribution.fractions,grid,h))
        roots=consume_root_distribution(root_distribution,boundary.transpiration)
    water=richards_step(hg,liquid,params,boundary.infiltration,boundary.evaporation,roots.sink,timestep,
        bottom=bottom,bottom_flux=bottom_water_flux,max_iterations=max_water_iterations,
        water_table_depth=water_table_depth,ice_mass=0. if phase_change_model is None else ice,
        ice_exponent=0. if phase_change_model is None else ice_exponent,equilibrium_water_table=equilibrium_water_table,
        allow_saturation_excess=saturation_excess,redistribute_deficit=redistribute_deficit)
    opts=dict(hydrologic_layers=h,bedrock=bedrock)
    old_properties=thermal_properties(grid,state.temperature,state.liquid,state.ice,params.porosity,thermal,**opts)
    new_liquid=extend_layers(water.liquid,grid,h)
    new_properties=thermal_properties(grid,state.temperature,new_liquid,state.ice,params.porosity,thermal,**opts)
    reference=273.15;cp=4188.;q=water.interface_flux;t=temperature-reference
    internal=cp*q[...,1:-1]*jnp.where(q[...,1:-1]>=0.,t[...,:-1],t[...,1:])
    top=cp*(boundary.infiltration*(boundary.infiltration_temperature-reference)-boundary.evaporation*t[...,0])
    bottom_advected=cp*q[...,-1]*jnp.where(q[...,-1]>=0.,t[...,-1],boundary.bottom_water_temperature-reference)
    shape=water.liquid.shape[:-1]
    advective=jnp.concatenate((jnp.broadcast_to(top,shape)[...,None],internal,
        jnp.broadcast_to(bottom_advected,shape)[...,None]),axis=-1)
    root_heat=cp*roots.sink*t
    # Do not put hydrologic drainage into the first rock layer. It leaves the
    # thermal control volume too, directly to the separately accounted aquifer.
    transport=extend_layers(advective[...,:-1]-advective[...,1:]-root_heat,grid,h)
    old_energy=old_properties.heat_capacity*(state.temperature-reference)-333700.*state.ice
    advected=old_energy+jnp.asarray(timestep)[...,None]*transport
    saturation=None
    saturation_valid=True
    excess_heat=0.
    if saturation_excess:
        dry_capacity=old_properties.heat_capacity[...,:h]-cp*liquid-2117.27*ice
        saturation=redistribute_saturation(water.liquid,ice,advected[...,:h],
            1000.*hg.thickness*params.porosity-1000./917.*ice,dry_capacity)
        new_liquid=extend_layers(saturation.liquid,grid,h)
        advected=advected.at[...,:h].set(saturation.enthalpy)
        new_properties=thermal_properties(grid,state.temperature,new_liquid,state.ice,params.porosity,thermal,**opts)
        saturation_valid=saturation.valid
        excess_heat=saturation.surface_enthalpy/timestep
    final_snow=None
    snow_melt=0.
    if phase_change_model is None:
        mixed=reference+advected/new_properties.heat_capacity
        heat=heat_diffusion_step(grid,mixed,new_properties,boundary.surface_heat,boundary.bottom_heat,
            timestep,implicit_fraction=implicit_fraction)
        final_state=SoilState(heat.temperature,new_liquid,state.ice)
        heat_valid=heat.valid&new_properties.valid&jnp.all(state.ice==0.,axis=-1)&jnp.all(state.temperature>=reference,axis=-1)
    elif phase_change_model == 'source_ordered':
        from ..biogeophys.phase_change import LATENT_FUSION

        # Water advection changes sensible energy without converting ice.
        mixed = reference + (advected + LATENT_FUSION * state.ice) / new_properties.heat_capacity
        result = source_soil_heat_step(
            grid, mixed, new_liquid, state.ice, new_properties,
            boundary.surface_heat, boundary.bottom_heat, timestep,
            porosity=extend_layers(params.porosity, grid, h, fill=.45),
            saturated_suction=extend_layers(params.saturated_suction, grid, h, fill=1.),
            exponent=extend_layers(params.exponent, grid, h, fill=2.),
            implicit_fraction=implicit_fraction)
        phase = result.phase
        temperature = result.conservative_temperature
        final_state = SoilState(temperature, phase.liquid, phase.ice)
        heat_valid = (result.sensible.valid & jnp.all(phase.valid, axis=-1)
                      & jnp.all((temperature >= 180.) & (temperature <= 350.), axis=-1)
                      & (jnp.abs(result.conservative_energy_residual) < 1e-6))
        heat = SoilHeatStep(temperature, result.sensible.interface_flux,
                            result.sensible.energy_residual,
                            result.conservative_energy_residual, heat_valid)
    else:
        from ..biogeophys.soil_phase import phase_heat_step
        phase=phase_heat_step(grid,new_liquid+state.ice,advected,params.porosity,thermal,
            boundary.surface_heat,boundary.bottom_heat,timestep,phase_model=phase_change_model,
            saturated_suction=params.saturated_suction,exponent=params.exponent,unresolved_snow=unresolved_snow,**opts)
        final_state=phase.state
        final_snow=phase.unresolved_snow
        snow_melt=phase.snow_melt
        heat=SoilHeatStep(final_state.temperature,phase.interface_flux,phase.energy_residual,phase.energy_residual,phase.valid)
        heat_valid=phase.valid
    final_properties=thermal_properties(grid,final_state.temperature,final_state.liquid,final_state.ice,params.porosity,thermal,**opts)
    final_energy=final_properties.heat_capacity*(final_state.temperature-reference)-333700.*final_state.ice
    expected=boundary.surface_heat-boundary.bottom_heat+top-bottom_advected-jnp.sum(root_heat,axis=-1)-excess_heat
    budget=jnp.sum(final_energy-old_energy,axis=-1)/timestep-expected
    if unresolved_snow is not None:budget=budget+(final_snow.enthalpy-unresolved_snow.enthalpy)/timestep
    valid=(saturation_valid&water.valid&heat_valid&roots.valid&old_properties.valid&final_properties.valid&(roots.unmet_demand<=1e-12)
        &jnp.isfinite(boundary.infiltration_temperature)&(boundary.infiltration_temperature>=reference)
        &jnp.isfinite(boundary.bottom_water_temperature)&(boundary.bottom_water_temperature>=reference)
        &jnp.isfinite(budget)&(jnp.abs(budget)<1e-5))
    if h<grid.centers.shape[0] and supplied_roots.ndim and supplied_roots.shape[-1]==grid.centers.shape[0]:
        valid &= jnp.all(supplied_roots[...,h:]==0.,axis=-1)
    return SoilColumnOutput(final_state,water,heat,roots,advective,budget,valid,saturation,final_snow,snow_melt)


class SoilSurface(NamedTuple):
    temperature: jax.Array
    specific_humidity: jax.Array
    relative_humidity: jax.Array
    valid: jax.Array


def soil_surface_conditions(grid,state,hydraulics,pressure,air_humidity,*,minimum_suction=-1e8,
                            vapor_gas_constant=(6.02214e26*1.38065e-23)/18.016,gravity=9.80616,
                            hydrologic_layers=None):
    """Ordinary-soil SurfaceHumidityMod branch, without snow/standing water.

    Preserves the source's qsat replacement before multiplying by hr when
    atmospheric humidity falls between hr*qsat and qsat. This is deliberately
    not replaced by the different bare/urban dew branch.
    """
    from ..biogeophys.soil_domain import hydrologic_grid,hydrologic_parameters,layer_count
    h=layer_count(grid,hydrologic_layers);hg=hydrologic_grid(grid,h)
    params=hydrologic_parameters(hydraulics,grid,h)
    temperature=state.temperature[...,0]
    psi=matric_suction(state.liquid[...,:h],hg,params,minimum_suction=minimum_suction)[...,0]
    hr=jnp.exp(psi/(vapor_gas_constant/gravity*1000.)/temperature)
    qs,_=saturation_specific_humidity(temperature,pressure)
    adjusted=jnp.where((qs>air_humidity)&(air_humidity>hr*qs),air_humidity,qs)
    q=hr*adjusted
    valid=(grid.valid&hydraulics_valid(params)&jnp.isfinite(q)&jnp.isfinite(pressure)&(pressure>0.)&(air_humidity>=0.)&(air_humidity<1.)
           &jnp.isfinite(temperature)&(temperature>=273.15)&jnp.all(state.ice==0.,axis=-1)
           &jnp.all(jnp.isfinite(state.liquid[...,:h])&(state.liquid[...,:h]>=0.)
                    &(state.liquid[...,:h]<=1000.*hg.thickness*params.porosity),axis=-1)
           &jnp.all(state.liquid[...,h:]==0.,axis=-1))
    return SoilSurface(temperature,q,hr,valid)


