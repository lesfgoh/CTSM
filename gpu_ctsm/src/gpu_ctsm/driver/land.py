"""Implicit ground/canopy energy coupled to conservative water stores.

Radiation and canopy geometry are prescribed per step. A physiology callback
recomputes leaves with root stress; an optional canopy solver adds atmospheric
stability. A scalar implicit root matches exchange T to the advanced surface.
Canopy stores have zero sensible capacity at freezing and retain snow latent
enthalpy; intercepted precipitation and root sensible heat enter canopy energy.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import WaterCycleState,SnowLayers
from ..biogeophys.canopy_hydrology import intercept_precipitation
from ..biogeophys.leaf import saturation_specific_humidity
from ..biogeophys.phase_change import enthalpy,decode_enthalpy,FREEZING,CP_WATER,CP_ICE,LATENT_FUSION
from ..biogeophys.soil_hydraulics import root_uptake
from ..biogeophys.soil_water import matric_suction
from ..biogeophys.soil_thermal import thermal_properties
from ..biogeophys.soil_surface import ground_exchange
from ..biogeophys.soil_domain import layer_count,hydrologic_grid,hydrologic_parameters,take_hydrologic
from .canopy_energy import solve_energy_canopy
from .water_cycle import WaterCycleBoundary,WaterCycleOutput,water_cycle_step


class LandForcing(NamedTuple):
    rain: jax.Array
    snow: jax.Array
    air_temperature: jax.Array  # actual precipitation temperature K, not potential T
    wind: jax.Array
    ground_shortwave: jax.Array  # prescribed absorbed W/m2, same radiation solution as canopy
    bottom_heat: jax.Array = 0.


class LandOutput(NamedTuple):
    state: WaterCycleState
    water: WaterCycleOutput
    canopy: object  # EnergyCanopyOutput or SurfaceCanopyOutput from optional solver
    ground: object
    surface_temperature: jax.Array
    surface_residual: jax.Array  # K
    energy_residual: jax.Array  # W/m2, whole modeled land storage and boundary flux ledger
    energy_input: jax.Array  # net radiative + precipitation enthalpy W/m2
    energy_output: jax.Array  # sensible/latent, water outflow and bottom W/m2
    valid: jax.Array


def land_enthalpy(grid,state,porosity,thermal,*,hydrologic_layers=None,bedrock=None):
    properties=thermal_properties(grid,state.soil.temperature,state.soil.liquid,state.soil.ice,porosity,thermal,
        hydrologic_layers=hydrologic_layers,bedrock=bedrock)
    soil=jnp.sum(properties.heat_capacity*(state.soil.temperature-FREEZING)-LATENT_FUSION*state.soil.ice,axis=-1)
    snow=jnp.sum(state.snow.enthalpy,axis=-1) if isinstance(state.snow,SnowLayers) else state.snow.enthalpy
    return (soil+snow+state.surface.enthalpy+CP_WATER*state.aquifer.water*(state.aquifer.temperature-FREEZING)
        -LATENT_FUSION*state.canopy.snow)


def land_step(grid,state,hydraulics,thermal,forcing,energy_inputs,transfer,physiology,
              root_fractions,closing_suction,opening_suction,timestep,interception_parameters,aquifer_parameters,*,
              initial_canopy_temperature=None,phase_change_model='clapp_hornberger',
              groundwater=True,snow_compaction=None,snow_layer_depth=.05,maximum_ponding=2.,
              saturated_fraction=0.,ice_exponent=6.,max_iterations=18,canopy_solver=None,
              hydrologic_layers=None,bedrock=None,hydrologic_bottom=None,equilibrium_flow=False,perched_parameters=None,saturation_excess=False,groundwater_parameters=None,pond_freezing=False,non_aquifer_parameters=None,defer_non_aquifer_drainage=False):
    """Solve exchange temperature against advanced soil/pond/snow temperature.

    physiology(T,q,rb,btran) returns PrescribedCanopyOutput. Optional
    canopy_solver(inputs,physiology,initial_T) returns a SurfaceCanopyOutput;
    its transfer/air temperature are then used for the ground fluxes too.
    The default keeps the supplied transfer fixed while solving leaf energy.
    Compile a closure over both callables, and reject the entire proposal on
    valid=False. Root gradients are implicit, conditional on active surface
    class and snow topology. New ponding changes the class on the next step;
    a pack melting out uses its final liquid outflow temperature for exchange.
    """
    if max_iterations<1:raise ValueError('max_iterations must be positive')
    x=energy_inputs
    if x.ground_tiles is not None:
        raise ValueError('ground_tiles requires fractional storage coupling; use fractional_land_step with FractionalSurfaceInputs')
    if groundwater_parameters is not None:
        saturation_excess=True
        ice_exponent=groundwater_parameters.ice_exponent
    h=layer_count(grid,hydrologic_layers);hg=hydrologic_grid(grid,h)
    hp=hydrologic_parameters(hydraulics,grid,h)
    interception=intercept_precipitation(state.canopy,forcing.rain,forcing.snow,
        forcing.air_temperature,forcing.wind,x.exposed_lai,x.exposed_sai,timestep,interception_parameters)
    snow_mass=jnp.sum(state.snow.water,axis=-1) if isinstance(state.snow,SnowLayers) else state.snow.water
    snow_on=(snow_mass+interception.snow_throughfall*timestep)>0.
    # Cold rain or frost can create ice: use the snow branch for cold rain.
    snow_on=snow_on|((interception.rain_throughfall>0.)&(forcing.air_temperature<FREEZING))
    pond_on=(~snow_on)&(state.surface.water>0.)
    roots=root_uptake(matric_suction(state.soil.liquid[...,:h],hg,hp),state.soil.temperature[...,:h],
        state.soil.liquid[...,:h]/(1000.*hg.thickness),hp.porosity,take_hydrologic(root_fractions,grid,h),0.,closing_suction,opening_suction,
        effective_porosity=hp.porosity-state.soil.ice[...,:h]/(917.*hg.thickness))
    root_enthalpy=CP_WATER*jnp.sum(roots.fractions*(state.soil.temperature[...,:h]-FREEZING),axis=-1)
    rain_h=CP_WATER*(forcing.air_temperature-FREEZING)
    snow_h=CP_ICE*(jnp.minimum(forcing.air_temperature,FREEZING)-FREEZING)-LATENT_FUSION
    precip_h=forcing.rain*rain_h+forcing.snow*snow_h
    through_h=interception.rain_throughfall*rain_h+interception.snow_throughfall*snow_h
    canopy_storage=-LATENT_FUSION*(interception.state.snow-state.canopy.snow)/timestep
    interception_heat=precip_h-through_h-canopy_storage
    opts=dict(hydrologic_layers=h,bedrock=bedrock)
    props=thermal_properties(grid,state.soil.temperature,state.soil.liquid,state.soil.ice,hp.porosity,thermal,**opts)
    pond_conductance=props.conductivity[...,0]/grid.centers[0]
    supply=jnp.where(snow_on,(snow_mass+timestep*(interception.rain_throughfall+interception.snow_throughfall))/timestep,
        state.surface.water/timestep+interception.rain_throughfall)
    # Soil extraction has its own implicit validity/supply checks.
    supply=jnp.where(snow_on|pond_on,supply,1e6)
    init_t=x.air_temperature if initial_canopy_temperature is None else initial_canopy_temperature
    def evaluate(tg):
        qs,_=saturation_specific_humidity(tg,x.pressure)
        psi=matric_suction(state.soil.liquid[...,:h],hg,hp)[...,0]
        hr=jnp.exp(psi/((6.02214e26*1.38065e-23/18.016)/9.80616*1000.)/tg)
        soil_q=hr*jnp.where((qs>x.air_humidity)&(x.air_humidity>hr*qs),x.air_humidity,qs)
        qg=jnp.where(snow_on|pond_on,qs,soil_q)
        wet_surface=snow_on|pond_on
        inputs=x._replace(ground_temperature=tg,ground_radiative_temperature=None,ground_humidity=qg,
            btran=roots.stress,wet_fraction=interception.wet_fraction,liquid_water=interception.state.liquid,
            snow_water=interception.state.snow,timestep=timestep,energy_source=x.energy_source+interception_heat,
            account_snow_storage=True,transpiration_enthalpy=root_enthalpy,
            ground_evaporation_limit=supply,soil_evaporation_beta=jnp.where(wet_surface,1.,x.soil_evaporation_beta),
            soil_vapor_resistance=jnp.where(wet_surface,0.,x.soil_vapor_resistance),
            litter_resistance=jnp.where(wet_surface,0.,x.litter_resistance))
        leaf=lambda t,q,rb:physiology(t,q,rb,roots.stress)
        canopy=(solve_energy_canopy(inputs,transfer,leaf,init_t) if canopy_solver is None
            else canopy_solver(inputs,leaf,init_t))
        active_transfer=transfer if canopy_solver is None else canopy.transfer
        air_t=canopy.energy.exchange.mixed_air_temperature if canopy_solver is None else canopy.canopy_air_temperature
        latent=jnp.where(snow_on&(tg<=FREEZING),2.501e6+LATENT_FUSION,2.501e6)
        ground=ground_exchange(tg,qg,canopy.energy.temperature,air_t,canopy.energy.canopy_humidity,active_transfer,
            forcing.ground_shortwave,x.incoming_longwave,x.air_density,x.canopy_emissivity,x.ground_emissivity,
            litter_resistance=inputs.litter_resistance,soil_beta=inputs.soil_evaporation_beta,
            latent_heat=latent,evaporation_limit=supply)
        pond_basal=jnp.where(pond_on,pond_conductance*(tg-state.soil.temperature[...,0]),0.)
        soil_heat=jnp.where(snow_on,0.,jnp.where(pond_on,pond_basal,ground.soil_heat))
        boundary=WaterCycleBoundary(forcing.rain,forcing.snow,forcing.air_temperature,forcing.wind,
            canopy.energy.exchange.wet_evaporation,jnp.where(wet_surface,0.,ground.evaporation),
            canopy.energy.exchange.transpiration,soil_heat,jnp.where(snow_on,ground.soil_heat,0.),
            forcing.bottom_heat,canopy.energy.temperature,jnp.where(pond_on,ground.evaporation,0.),
            jnp.where(snow_on,ground.evaporation,0.),jnp.where(pond_on,ground.soil_heat-pond_basal,0.),tg)
        water=water_cycle_step(grid,state,hydraulics,thermal,boundary,root_fractions,closing_suction,opening_suction,
            x.exposed_lai,x.exposed_sai,timestep,interception_parameters,aquifer_parameters,
            phase_change_model=phase_change_model,groundwater=groundwater,snow_compaction=snow_compaction,
            snow_layer_depth=snow_layer_depth,maximum_ponding=maximum_ponding,saturated_fraction=saturated_fraction,
            ice_exponent=ice_exponent,hydrologic_bottom=hydrologic_bottom,equilibrium_flow=equilibrium_flow,perched_parameters=perched_parameters,saturation_excess=saturation_excess,groundwater_parameters=groundwater_parameters,pond_freezing=pond_freezing,non_aquifer_parameters=non_aquifer_parameters,defer_non_aquifer_drainage=defer_non_aquifer_drainage,**opts)
        snow_t=jnp.where(water.snow.ice>0.,water.snow.temperature,water.snow.drainage_temperature)
        if pond_freezing:
            combined=decode_enthalpy(water.state.snow.water,water.state.snow.enthalpy)
            combined_t=combined.temperature[...,0] if isinstance(water.state.snow,SnowLayers) else combined.temperature
            combined_mass=water.state.snow.water[...,0] if isinstance(water.state.snow,SnowLayers) else water.state.snow.water
            snow_t=jnp.where(combined_mass>0.,combined_t,snow_t)
        pond_temperature=water.surface.water_temperature
        if saturation_excess:
            pond_temperature=jnp.where(water.state.surface.water>0.,
                water.saturation_surface.water_temperature,pond_temperature)
        if water.drainage_surface is not None:
            pond_temperature=jnp.where(water.state.surface.water>0.,water.drainage_surface.water_temperature,pond_temperature)
        if water.non_aquifer is not None:
            pond_temperature=jnp.where(water.state.surface.water>0.,FREEZING+water.state.surface.enthalpy/(CP_WATER*jnp.where(water.state.surface.water>0.,water.state.surface.water,1.)),pond_temperature)
        target=jnp.where(snow_on,snow_t,jnp.where(pond_on,pond_temperature,water.state.soil.temperature[...,0]))
        return tg-target,canopy,ground,water,latent
    snow_initial=decode_enthalpy(state.snow.water,state.snow.enthalpy).temperature
    if isinstance(state.snow,SnowLayers):snow_initial=snow_initial[...,0]
    pond_initial=FREEZING+state.surface.enthalpy/(CP_WATER*jnp.where(state.surface.water>0.,state.surface.water,1.))
    initial=jnp.where(snow_on,jnp.minimum(snow_initial,FREEZING),jnp.where(pond_on,pond_initial,state.soil.temperature[...,0]))
    f=lambda t:evaluate(t)[0]
    def solve(f,guess):
        def iteration(_,t):
            value,linear=jax.linearize(f,t)
            delta=value/linear(jnp.ones_like(t))
            candidate=jnp.clip(t-jnp.clip(delta,-5.,5.),200.,330.)
            return jnp.where(jnp.abs(value)<1e-7,t,candidate)
        return jax.lax.fori_loop(0,max_iterations,iteration,guess)
    temperature=jax.lax.custom_root(f,initial,solve,lambda linear,y:y/linear(jnp.ones_like(y)))
    residual,canopy,ground,water,latent=evaluate(temperature)
    # Global modeled enthalpy ledger; all internal water/heat transfers cancel.
    energy_input=x.absorbed_shortwave+forcing.ground_shortwave+canopy.energy.exchange.net_longwave+ground.net_longwave+precip_h+x.energy_source
    energy_input=energy_input+water.source_energy_change/timestep
    vapor_h=jnp.where(snow_on,water.snow.vapor_enthalpy,
        CP_WATER*ground.evaporation*(jnp.where(pond_on,temperature,state.soil.temperature[...,0])-FREEZING))
    baseflow_heat=(CP_WATER*water.aquifer.baseflow*(water.state.aquifer.temperature-FREEZING)
        if groundwater_parameters is None and non_aquifer_parameters is None else water.aquifer.enthalpy_flux)
    outflow_h=CP_WATER*water.surface.runoff*(water.surface.water_temperature-FREEZING)+baseflow_heat
    if water.perched is not None:outflow_h=outflow_h+water.perched.enthalpy_flux
    if water.saturation_surface is not None:
        outflow_h=outflow_h+CP_WATER*water.saturation_surface.runoff*(water.saturation_surface.water_temperature-FREEZING)
    if water.drainage_surface is not None:
        outflow_h=outflow_h+CP_WATER*water.drainage_surface.runoff*(water.drainage_surface.water_temperature-FREEZING)
    energy_output=(canopy.energy.exchange.sensible_heat+ground.sensible_heat+canopy.energy.exchange.latent_heat
        +latent*ground.evaporation+vapor_h+outflow_h+forcing.bottom_heat)
    budget=(land_enthalpy(grid,water.state,hp.porosity,thermal,**opts)-land_enthalpy(grid,state,hp.porosity,thermal,**opts))/timestep-energy_input+energy_output
    valid=(water.valid&canopy.valid&ground.valid&roots.valid&props.valid&jnp.isfinite(residual)&(jnp.abs(residual)<1e-6)
        &jnp.isfinite(budget)&(jnp.abs(budget)<1e-4))
    return LandOutput(water.state,water,canopy,ground,temperature,residual,budget,energy_input,energy_output,valid)
