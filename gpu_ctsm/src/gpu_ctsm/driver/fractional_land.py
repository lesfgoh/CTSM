"""Three-surface energy root over a shared soil/groundwater column."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SnowLayers,WaterCycleState
from ..biogeophys.fractional_exchange import (GroundTiles,fractional_ground_exchange,
    FractionalGroundExchange,mosaic_ground_exchange,column_ground_exchange)
from ..biogeophys.canopy_hydrology import intercept_precipitation
from ..biogeophys.leaf import saturation_specific_humidity
from ..biogeophys.soil_domain import layer_count,hydrologic_grid,hydrologic_parameters,take_hydrologic
from ..biogeophys.soil_hydraulics import root_uptake
from ..biogeophys.root_profiles import RootDistribution,consume_root_distribution,column_root_uptake
from ..biogeophys.soil_water import matric_suction,_linear_solve
from ..biogeophys.soil_thermal import thermal_properties
from ..biogeophys.phase_change import decode_enthalpy,FREEZING,CP_WATER,CP_ICE,LATENT_FUSION
from .water_cycle import water_cycle_step,WaterCycleBoundary,WaterCycleOutput,column_canopy_water
from .canopy_energy import solve_energy_canopy,EnergyCanopyOutput
from .surface_canopy import SurfaceCanopyOutput
from .land import land_enthalpy


class FractionalSurfaceInputs(NamedTuple):
    fraction: jax.Array  # trailing [soil, snow, pond]; held over this step
    absorbed_shortwave: jax.Array  # W/m2 of each tile's OWN area
    emissivity: jax.Array


class FractionalLandOutput(NamedTuple):
    state: WaterCycleState
    water: WaterCycleOutput
    canopy: EnergyCanopyOutput | SurfaceCanopyOutput
    ground: FractionalGroundExchange
    surface_temperature: jax.Array  # (...,3), soil/snow/pond
    surface_residual: jax.Array
    energy_residual: jax.Array  # W/m2 column area
    energy_input: jax.Array
    energy_output: jax.Array
    valid: jax.Array
    canopy_fraction: jax.Array = 1.  # canopy diagnostics use local vegetated area
    patch_water: object = None
    column_transpiration: object = None
    patch_plant_water: object = None  # per-patch transpiration and layer extraction rates
    surface_sensible_heat: jax.Array = 0.  # W/m2 column area, positive to atmosphere
    surface_latent_heat: jax.Array = 0.  # W/m2 column area, positive to atmosphere
    canopy_sensible_heat: jax.Array = 0.
    ground_sensible_heat: jax.Array = 0.


def column_turbulent_fluxes(canopy_sensible,canopy_latent,ground_sensible,ground_latent):
    """Combine column-area turbulent fluxes for history.

    Sensible and latent heat are W/m2 of column (gridcell) area, positive to
    the atmosphere, matching archived FSH/EFLX_LH_TOT.
    """
    return canopy_sensible+ground_sensible,canopy_latent+ground_latent


def liquid_runoff(runoff,baseflow):
    """Total liquid runoff, excluding a separate solid ice export.

    Runoff and baseflow are mm/s column-area liquid exports, matching
    archived QRUNOFF. Runoff must be taken from the water state after source
    topology and any non-deferred drainage stage have completed.
    """
    return runoff+baseflow


class FractionalCanopyPatches(NamedTuple):
    weight: jax.Array
    water: object
    prepare: object  # slot -> (energy inputs, transfer, mosaic, PFT root boundary, initial temperature, tile shortwave)
    physiology: object  # (slot, temperature, humidity, resistance, cohort stress) -> fluxes


def bare_soil_suction(liquid,ice,grid,params):
    """SurfaceHumidityMod.F90:132-137 bare-soil suction from liquid and ice.

    The top hydrologic layer's liquid and ice are separate mass stores; CTSM
    divides them by denh2o and denice before forming the saturated fraction.
    """
    equivalent_liquid = liquid + (1000. / 917.) * ice
    return matric_suction(equivalent_liquid,grid,params)[...,0]


def bare_soil_relative_humidity(psi, temperature, *,vapor_gas_constant=(6.02214e26*1.38065e-23)/18.016,
        gravity=9.80616):
    """SurfaceHumidityMod.F90:138 bare-soil hr from stored suction and temperature.

    ``temperature`` is the stored top-soil temperature; it is an input to this
    factor, not a trial energy-solve unknown.
    """
    return jnp.exp(psi/(vapor_gas_constant/gravity*1000.)/temperature)


def bare_soil_specific_humidity(relative_humidity,saturation,air_humidity,hold_atmospheric_humidity):
    """SurfaceHumidityMod.F90:187-191 bare-soil qg with a stored hr factor.

    ``saturation`` is QSat at the trial top-soil temperature and
    ``relative_humidity`` is the stored hr. Only ``saturation`` carries a
    trial-temperature derivative, matching the source's dqgdT (F90:189,197-203);
    the alternative branch substitutes atmospheric humidity for qsat and so
    has a zero trial derivative.
    """
    return relative_humidity*jnp.where(hold_atmospheric_humidity,air_humidity,saturation)


def fractional_land_step(grid,state,hydraulics,thermal,forcing,energy_inputs,transfer,physiology,
        root_fractions,closing_suction,opening_suction,timestep,interception_parameters,aquifer_parameters,
        surfaces: FractionalSurfaceInputs,*,initial_canopy_temperature=None,
        phase_change_model='clapp_hornberger',canopy_solver=None,
        canopy_temperature_bounds=None,max_iterations=24,
        hydrologic_layers=None,bedrock=None,mosaic=None,root_boundary=None,
        snow_layer_absorption=None,patches=None,**water_options):
    """Advance prescribed fractional soil/snow/pond surfaces with one canopy.

    Storage and ledgers use column area. Snow physics is solved on covered
    area with consistent conversion of water, enthalpy, depth and fluxes.
    Fractions and active topology are held over this step; history/cover
    evolution and within-step event handling must be supplied by its caller.
    Physiology and optional atmospheric solver have the land_step contracts.
    Optional mosaic uses local vegetated canopy energy diagnostics and column
    stores/ledgers, with separate bare-ground heat/vapor/longwave. Input
    canopy shortwave and LAI/SAI then use vegetated area; incoming stores
    and energy_source use column area.
    Optional snow_layer_absorption is the source-redistributed shortwave
    profile (snow slots plus underlying soil), per snow-covered area, already
    averaged over canopy/bare mosaic. Its sum must equal that snow tile's SW.
    The profile must match the prepared thermal snow geometry; layer activation
    and cache redistribution must be resolved by the caller before supplying it.
    Optional canopy_temperature_bounds replace the built-in canopy energy
    solver's default (230, 340) K numerical window; they are ignored when
    canopy_solver replaces the built-in solver.
    """
    if max_iterations<1:raise ValueError('max_iterations must be positive')
    if jnp.shape(surfaces.fraction)[-1:]!=(3,):raise ValueError('three fractions required: soil, snow, pond')
    x=energy_inputs
    if x.ground_tiles is not None:raise ValueError('fractional_land_step constructs ground_tiles from evolving state')
    water_options=dict(water_options)
    if patches is not None and (mosaic is not None or root_boundary is not None
            or snow_layer_absorption is not None or jnp.ndim(state.canopy.liquid) != 0):
        raise ValueError('patch canopies require a single shared column and patch-local boundaries')
    if 'root_distribution' in water_options:
        raise ValueError('supply root_boundary so canopy and soil share one uptake distribution')
    fv=1. if mosaic is None else jnp.asarray(mosaic.fraction)
    if mosaic is not None:water_options['canopy_fraction']=fv
    if 'snow_fraction' in water_options:raise ValueError('snow fraction comes from surfaces.fraction')
    water_options.setdefault('groundwater',True)
    f=jnp.asarray(surfaces.fraction);bare,fsnow,pond=f[...,0],f[...,1],f[...,2]
    layer_sw=None;profile_valid=True
    if snow_layer_absorption is not None:
        if not isinstance(state.snow,SnowLayers):raise ValueError('snow-layer absorption requires SnowLayers')
        if jnp.shape(snow_layer_absorption)[-1:]!=(state.snow.water.shape[-1]+1,):
            raise ValueError('snow-layer absorption needs capacity plus soil')
        layer_sw=jnp.asarray(snow_layer_absorption)
        expected=surfaces.absorbed_shortwave[...,1] if mosaic is None else (
            fv*surfaces.absorbed_shortwave[...,1]+(1.-fv)*mosaic.bare_absorbed_shortwave[...,1])
        profile_valid=jnp.all(jnp.isfinite(layer_sw),axis=-1)&(jnp.abs(jnp.sum(layer_sw,axis=-1)-expected)<1e-5)
    h=layer_count(grid,hydrologic_layers);hg=hydrologic_grid(grid,h)
    hp=hydrologic_parameters(hydraulics,grid,h)
    options=dict(hydrologic_layers=h,bedrock=bedrock)
    rain_h=CP_WATER*(forcing.air_temperature-FREEZING)
    snow_h=CP_ICE*(jnp.minimum(forcing.air_temperature,FREEZING)-FREEZING)-LATENT_FUSION
    precip_h=forcing.rain*rain_h+forcing.snow*snow_h

    def intercept(storage, energy, fraction):
        return intercept_precipitation(storage, forcing.rain, forcing.snow,
            forcing.air_temperature, forcing.wind, energy.exposed_lai, energy.exposed_sai,
            timestep, interception_parameters, model=water_options.get("interception_model", "clm5"),
            canopy_fraction=fraction)

    def interception_heat(caught, storage):
        return (precip_h - caught.rain_throughfall * rain_h - caught.snow_throughfall * snow_h
                + LATENT_FUSION * (caught.state.snow - storage.snow) / timestep)

    if patches is None:
        interception = intercept(state.canopy, x, None if mosaic is None else fv)
        canopy_heat = interception_heat(interception, state.canopy)
        rain_through, snow_through = interception.rain_throughfall, interception.snow_throughfall
        if callable(root_boundary):
            root_boundary = root_boundary(state.soil)
        if root_boundary is None:
            roots=root_uptake(matric_suction(state.soil.liquid[...,:h],hg,hp),state.soil.temperature[...,:h],
                state.soil.liquid[...,:h]/(1000.*hg.thickness),hp.porosity,
                take_hydrologic(root_fractions,grid,h),0.,closing_suction,opening_suction,
                effective_porosity=hp.porosity-state.soil.ice[...,:h]/(917.*hg.thickness))
        else:
            roots=consume_root_distribution(root_boundary.distribution,0.)
            water_options['root_distribution']=root_boundary.distribution
        canopy_fraction = fv
    else:
        slots = jnp.arange(patches.weight.size)
        patch_inputs, drag, cover, root, guess, patch_shortwave = jax.vmap(patches.prepare)(slots)
        canopy_fraction = jnp.ones_like(patches.weight) if cover is None else cover.fraction
        caught = intercept(patches.water, patch_inputs, None if cover is None else canopy_fraction)
        patch_heat = interception_heat(caught, patches.water)

        def reduce(values):
            active = (patches.weight > 0.).reshape((-1,) + (1,) * (values.ndim - 1))
            return jnp.tensordot(patches.weight, jnp.where(active, values, 0.), axes=1)

        rain_through, snow_through = reduce(caught.rain_throughfall), reduce(caught.snow_throughfall)
    snow_mass=jnp.sum(state.snow.water,axis=-1) if isinstance(state.snow,SnowLayers) else state.snow.water
    props=thermal_properties(grid,state.soil.temperature,state.soil.liquid,state.soil.ice,hp.porosity,thermal,**options)
    conductance=props.conductivity[...,0]/grid.centers[0]
    def stack(*v):return jnp.stack(jnp.broadcast_arrays(*v),axis=-1)
    safe_snow=jnp.where(fsnow>0.,fsnow,1.);safe_pond=jnp.where(pond>0.,pond,1.)
    no_layers=water_options.get('unresolved_snow_mask')
    resolved_fraction=fsnow if no_layers is None else jnp.where(no_layers,0.,fsnow)
    supply=stack(1e6,(snow_mass/timestep+snow_through+resolved_fraction*rain_through)/safe_snow,
        (state.surface.water/timestep+(1.-resolved_fraction)*rain_through)/safe_pond)
    init_t=x.air_temperature if initial_canopy_temperature is None else initial_canopy_temperature
    decoded=decode_enthalpy(state.snow.water,state.snow.enthalpy)
    snow_initial=decoded.temperature[...,0] if isinstance(state.snow,SnowLayers) else decoded.temperature
    pond_initial=FREEZING+state.surface.enthalpy/(CP_WATER*jnp.where(state.surface.water>0.,state.surface.water,1.))
    initial=stack(state.soil.temperature[...,0],snow_initial,pond_initial)
    def solve_patch(x, transfer, physiology, roots, cohort_stress, interception,
                    canopy_heat, fraction, mosaic, shortwave, tiles, latent, init_t):
        safe_fraction = jnp.where(fraction > 0., fraction, 1.)
        root_h = CP_WATER * jnp.sum(roots.fractions * (state.soil.temperature[..., :h] - FREEZING), axis=-1)
        inputs=x._replace(ground_tiles=tiles,ground_temperature=jnp.sum(f*tiles.temperature,axis=-1),
            ground_humidity=jnp.sum(f*tiles.humidity,axis=-1),ground_radiative_temperature=None,
            btran=roots.stress,wet_fraction=interception.wet_fraction,liquid_water=interception.state.liquid/safe_fraction,
            snow_water=interception.state.snow/safe_fraction,timestep=timestep,energy_source=(x.energy_source+canopy_heat)/safe_fraction,
            account_snow_storage=True,transpiration_enthalpy=root_h,ground_evaporation_limit=None)
        leaf=lambda t,q,rb:physiology(t,q,rb,cohort_stress)
        canopy_kwargs={} if canopy_temperature_bounds is None else dict(
            temperature_bounds=canopy_temperature_bounds)
        canopy=(solve_energy_canopy(inputs,transfer,leaf,init_t,**canopy_kwargs)
            if canopy_solver is None else canopy_solver(inputs,leaf,init_t))
        active_transfer=transfer if canopy_solver is None else canopy.transfer
        air_t=canopy.energy.exchange.mixed_air_temperature if canopy_solver is None else canopy.canopy_air_temperature
        ground=fractional_ground_exchange(tiles,shortwave,canopy.energy.temperature,air_t,
            canopy.energy.canopy_humidity,active_transfer,x.incoming_longwave,x.air_density,x.canopy_emissivity,
            latent_heat=latent)
        if mosaic is not None:
            ground=mosaic_ground_exchange(ground,tiles,mosaic,x.air_temperature,x.air_temperature,
                x.air_humidity,x.incoming_longwave,x.air_density,latent)
        return canopy, ground
    # CTSM calls CalculateSurfaceHumidity once from the stored state, before
    # the surface-flux and soil-temperature solves (clm_driver.F90 bgp1 vs
    # SoilTemperature). The bare-soil hr and the qsat replacement are therefore
    # held fixed here, while qsat inside evaluate keeps its trial-temperature
    # derivative. This avoids crossing a humidity discontinuity inside Newton.
    psi=bare_soil_suction(state.soil.liquid[...,:h],state.soil.ice[...,:h],hg,hp)
    stored_soil_temperature=state.soil.temperature[...,0]
    stored_relative_humidity=bare_soil_relative_humidity(psi,stored_soil_temperature)
    initial_qs,_=saturation_specific_humidity(stored_soil_temperature,x.pressure)
    hold_atmospheric_humidity=(initial_qs>x.air_humidity)&(
        x.air_humidity>stored_relative_humidity*initial_qs)
    def evaluate(temperatures):
        t_soil,t_snow,t_pond=temperatures[...,0],temperatures[...,1],temperatures[...,2]
        qs,_=saturation_specific_humidity(temperatures,jnp.asarray(x.pressure)[...,None])
        soil_q=bare_soil_specific_humidity(stored_relative_humidity,qs[...,0],
            x.air_humidity,hold_atmospheric_humidity)
        q=qs.at[...,0].set(soil_q)
        tiles=GroundTiles(f,temperatures,q,surfaces.emissivity,stack(x.litter_resistance,0.,0.),
            stack(x.soil_evaporation_beta,1.,1.),stack(x.soil_vapor_resistance,0.,0.),supply)
        latent=stack(2.501e6,jnp.where(t_snow<=FREEZING,2.501e6+LATENT_FUSION,2.501e6),2.501e6)
        patch_water = None
        patch_plant_water = None
        root_options = {}
        if patches is None:
            canopy, ground = solve_patch(x, transfer, physiology, roots,
                roots.stress if root_boundary is None else root_boundary.cohort_stress,
                interception, canopy_heat, fv, mosaic, surfaces.absorbed_shortwave, tiles, latent, init_t)
            exchange = canopy.energy.exchange
            wet = fv * exchange.wet_evaporation
            transpiration = fv * exchange.transpiration
            canopy_temperature = canopy.energy.temperature
            canopy_in = fv * (x.absorbed_shortwave + exchange.net_longwave) + x.energy_source
            canopy_out = fv * (exchange.sensible_heat + exchange.latent_heat)
            canopy_sensible_heat = fv * exchange.sensible_heat
            canopy_latent_heat = fv * exchange.latent_heat
            valid_canopy = canopy.valid & roots.valid
            local_sw = surfaces.absorbed_shortwave if mosaic is None else (
                fv[..., None] * surfaces.absorbed_shortwave + (1. - fv[..., None]) * mosaic.bare_absorbed_shortwave)
        else:
            def one(slot, local, drag, cover, root, guess, shortwave, caught, heat, fraction):
                local_tiles = tiles._replace(
                    litter_resistance=stack(local.litter_resistance, 0., 0.),
                    evaporation_beta=stack(local.soil_evaporation_beta, 1., 1.),
                    vapor_resistance=stack(local.soil_vapor_resistance, 0., 0.))
                leaf = lambda t, q, rb, stress: patches.physiology(slot, t, q, rb, stress)
                canopy, ground = solve_patch(local, drag, leaf, root.distribution,
                    root.cohort_stress, caught, heat, fraction, cover, shortwave, local_tiles, latent, guess)
                if cover is not None:
                    shortwave = fraction * shortwave + (1. - fraction) * cover.bare_absorbed_shortwave
                    # With no canopy energy balance, offset the atmospheric
                    # sensible enthalpy assigned to inherited throughfall at
                    # the ground boundary. The canopy store has no sensible heat.
                    release_heat = jnp.where(fraction == 0., heat, 0.)
                    ground = ground._replace(
                        local=ground.local._replace(soil_heat=ground.local.soil_heat + release_heat),
                        total=ground.total._replace(soil_heat=ground.total.soil_heat + release_heat))
                return canopy, ground, shortwave

            canopy, patch_ground, shortwave = jax.vmap(one)(slots, patch_inputs, drag,
                cover, root, guess, patch_shortwave, caught, patch_heat, canopy_fraction)
            fraction = canopy_fraction
            distribution = root.distribution
            exchange = canopy.energy.exchange
            def canopy_flux(value):
                return fraction * jnp.where(fraction > 0., value, 0.)

            patch_water = column_canopy_water(patches.water, caught,
                canopy_flux(exchange.wet_evaporation),
                jnp.where(fraction > 0., canopy.energy.temperature, patch_inputs.air_temperature),
                timestep, patches.weight)
            ground = column_ground_exchange(patch_ground, patches.weight)
            root_sink = column_root_uptake(distribution, canopy_flux(exchange.transpiration), patches.weight)
            patch_rate = jnp.where(patches.weight > 0., canopy_flux(exchange.transpiration), 0.)
            patch_roots = jnp.where(patches.weight[:, None] > 0., distribution.fractions, 0.)
            patch_plant_water = (patch_rate, patch_rate[:, None] * patch_roots)
            root_options['root_distribution'] = RootDistribution(root_sink.stress, root_sink.fractions, root_sink.valid)
            transpiration = reduce(canopy_flux(exchange.transpiration))
            wet, canopy_temperature = patch_water.wet_evaporation, None
            canopy_in = reduce(canopy_flux(patch_inputs.absorbed_shortwave + exchange.net_longwave)
                               + patch_inputs.energy_source)
            canopy_out = reduce(canopy_flux(exchange.sensible_heat + exchange.latent_heat))
            canopy_sensible_heat = reduce(canopy_flux(exchange.sensible_heat))
            canopy_latent_heat = reduce(canopy_flux(exchange.latent_heat))
            local_sw = reduce(shortwave)
            valid_canopy = (jnp.all((patches.weight == 0.) | (fraction == 0.) | canopy.valid)
                            & root_sink.valid & (root_sink.unmet_demand <= 1e-12))
        evaporation=f*ground.local.evaporation
        heat=f*ground.local.soil_heat
        pond_basal=pond*conductance*(t_pond-state.soil.temperature[...,0])
        boundary=WaterCycleBoundary(forcing.rain,forcing.snow,forcing.air_temperature,forcing.wind,
            wet,evaporation[...,0],transpiration,
            heat[...,0]+pond_basal,heat[...,1],forcing.bottom_heat,canopy_temperature,
            evaporation[...,2],evaporation[...,1],heat[...,2]-pond_basal,t_pond,t_snow)
        if layer_sw is not None:
            transmitted=fsnow*layer_sw[...,-1]
            boundary=boundary._replace(soil_heat=boundary.soil_heat+transmitted,
                snow_heat=boundary.snow_heat-transmitted,snow_layer_heat=fsnow[...,None]*layer_sw[...,:-1])
        water=water_cycle_step(grid,state,hydraulics,thermal,boundary,root_fractions,closing_suction,opening_suction,
            x.exposed_lai,x.exposed_sai,timestep,interception_parameters,aquifer_parameters,
            phase_change_model=phase_change_model,snow_fraction=fsnow,
            canopy_water=patch_water,**options,**water_options,**root_options)
        snow_t=water.snow.temperature
        if water_options.get('pond_freezing',False):
            phase=decode_enthalpy(water.state.snow.water,water.state.snow.enthalpy)
            combined=phase.temperature[...,0] if isinstance(state.snow,SnowLayers) else phase.temperature
            total=jnp.sum(water.state.snow.water,axis=-1) if isinstance(state.snow,SnowLayers) else water.state.snow.water
            snow_t=jnp.where(total>0.,combined,snow_t)
        if water.snow_collapse is not None:
            # Resolved exchange used the pre-collapse snow layer this interval.
            # Its end-of-interval transfer is a separate conservative stage.
            snow_t=jnp.where(water.snow_collapse.mask,water.snow.temperature,snow_t)
        if no_layers is not None:
            snow_t=jnp.where(no_layers,water.state.soil.temperature[...,0],snow_t)
        pond_t=water.surface.water_temperature
        if water.saturation_surface is not None:
            pond_t=jnp.where(water.state.surface.water>0.,water.saturation_surface.water_temperature,pond_t)
        if water.collapse_surface is not None:
            pond_t=jnp.where(water.state.surface.water>0.,water.collapse_surface.water_temperature,pond_t)
        if water.unresolved_surface is not None:
            pond_t=jnp.where(water.state.surface.water>0.,water.unresolved_surface.water_temperature,pond_t)
        if water.drainage_surface is not None:
            pond_t=jnp.where(water.state.surface.water>0.,water.drainage_surface.water_temperature,pond_t)
        if water.non_aquifer is not None:
            pond_t=jnp.where(water.state.surface.water>0.,FREEZING+water.state.surface.enthalpy/(CP_WATER*jnp.where(water.state.surface.water>0.,water.state.surface.water,1.)),pond_t)
        target=stack(water.state.soil.temperature[...,0],snow_t,pond_t)
        target=jnp.where(f>0.,target,initial)
        return (temperatures-target,canopy,ground,water,evaporation,latent,local_sw,
                canopy_in,canopy_out,canopy_sensible_heat,canopy_latent_heat,
                valid_canopy,patch_water,transpiration,patch_plant_water)
    function=lambda t:evaluate(t)[0]
    def solve(fn,guess):
        # After a batch element converges the update is the identity. Stop
        # instead of re-evaluating the whole surface step for it; the retained
        # state is the same value fori_loop would return.
        def iteration(carry):
            t,done,count=carry
            value,linear=jax.linearize(fn,t)
            delta=_linear_solve(linear,-value)
            # Dry tropical soil can exceed 340 K while the budget closes; this
            # 350 K edge is a numerical cap, not a source-physics limit.
            proposal=jnp.clip(t+jnp.clip(delta,-5.,5.),200.,350.)
            done=jnp.max(jnp.abs(value),axis=-1,keepdims=True)<1e-7
            return jnp.where(done,t,proposal),done,count+1
        def unfinished(carry):
            _,done,count=carry
            return (count<max_iterations)&~jnp.all(done)
        temperatures,_,_=jax.lax.while_loop(unfinished,iteration,
            (guess,jnp.zeros(jnp.shape(guess)[:-1]+(1,),bool),jnp.array(0,jnp.int32)))
        return temperatures
    temperatures=jax.lax.custom_root(function,initial,solve,_linear_solve)
    (residual,canopy,ground,water,evaporation,latent,local_sw,canopy_in,
     canopy_out,canopy_sensible_heat,canopy_latent_heat,valid_canopy,patch_water,
     transpiration,patch_plant_water)=evaluate(temperatures)
    sw=jnp.sum(f*local_sw,axis=-1)
    # Archived monthly history uses gridcell-mean turbulent fluxes. Canopy
    # fluxes are per vegetated area times the canopy fraction; ground fluxes
    # are already column means after tile/patch weighting.
    surface_sensible,surface_latent=column_turbulent_fluxes(
        canopy_sensible_heat,canopy_latent_heat,
        ground.total.sensible_heat,jnp.sum(latent*evaporation,axis=-1))
    energy_in=canopy_in+sw+ground.total.net_longwave+precip_h
    energy_in=energy_in+water.source_energy_change/timestep
    vapor_h=(CP_WATER*evaporation[...,0]*(state.soil.temperature[...,0]-FREEZING)
        +CP_WATER*evaporation[...,2]*(temperatures[...,2]-FREEZING)+water.snow.vapor_enthalpy)
    baseflow_h=(CP_WATER*water.aquifer.baseflow*(water.state.aquifer.temperature-FREEZING)
        if water_options.get('groundwater_parameters') is None and water_options.get('non_aquifer_parameters') is None else water.aquifer.enthalpy_flux)
    runoff_h=water.surface.runoff_enthalpy+baseflow_h
    if water.perched is not None:runoff_h=runoff_h+water.perched.enthalpy_flux
    if water.saturation_surface is not None:
        runoff_h=runoff_h+water.saturation_surface.runoff_enthalpy
    if water.collapse_surface is not None:
        runoff_h=runoff_h+water.collapse_surface.runoff_enthalpy
    if water.unresolved_surface is not None:
        runoff_h=runoff_h+water.unresolved_surface.runoff_enthalpy
    if water.drainage_surface is not None:
        runoff_h=runoff_h+water.drainage_surface.runoff_enthalpy
    energy_out=(canopy_out+ground.total.sensible_heat
        +jnp.sum(latent*evaporation,axis=-1)+vapor_h+runoff_h+forcing.bottom_heat)
    budget=(land_enthalpy(grid,water.state,hp.porosity,thermal,**options)
        -land_enthalpy(grid,state,hp.porosity,thermal,**options))/timestep-energy_in+energy_out
    valid=(profile_valid&water.valid&valid_canopy&ground.valid&props.valid
        &jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<1e-6),axis=-1)
        &jnp.isfinite(budget)&(jnp.abs(budget)<1e-4)
        &jnp.isfinite(forcing.ground_shortwave)&(jnp.abs(sw-forcing.ground_shortwave)<1e-8)
        &((pond>0.)|(state.surface.water<=1e-8)))
    return FractionalLandOutput(water.state,water,canopy,ground,temperatures,residual,
        budget,energy_in,energy_out,valid,canopy_fraction,patch_water,transpiration,patch_plant_water,
        surface_sensible,surface_latent,canopy_sensible_heat,ground.total.sensible_heat)
