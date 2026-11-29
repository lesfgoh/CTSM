"""Non-biomass CTSM canopy energy/humidity closure at fixed transfer state.

Flux equations follow CanopyFluxesMod. The coupled root solves the converged
nonlinear equations instead of reproducing the host's clipped/linearized
Newton and atmospheric stability iteration. Canopy stores are updated once
from the final evaporation/transpiration rates, not during root iterations.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .aerodynamics import CanopyTransfer
from .leaf import saturation_specific_humidity
from ..state.hydrology import CanopyWater
from .fractional_exchange import GroundTiles,tile_boundary


class EnergyConstants(NamedTuple):
    stefan_boltzmann: jax.Array = 5.67e-8
    air_heat_capacity: jax.Array = 1004.64
    latent_heat: jax.Array = 2.501e6


class CanopyEnergyInputs(NamedTuple):
    air_temperature: jax.Array  # K, source thm at canopy forcing height
    air_humidity: jax.Array  # kg/kg
    ground_temperature: jax.Array  # K, fixed while solving foliage energy
    ground_humidity: jax.Array  # kg/kg; supplied by soil/snow surface calculation
    pressure: jax.Array  # Pa
    air_density: jax.Array  # kg/m3
    absorbed_shortwave: jax.Array  # W/m2 ground, leaves+stems+canopy snow
    incoming_longwave: jax.Array  # W/m2
    canopy_emissivity: jax.Array  # effective emissivity/attenuation from host
    ground_emissivity: jax.Array
    exposed_lai: jax.Array
    exposed_sai: jax.Array
    wet_fraction: jax.Array  # held fixed during this solve (hydrology input)
    btran: jax.Array
    liquid_water: jax.Array  # kg/m2 = mm
    snow_water: jax.Array  # kg/m2 liquid-water equivalent
    timestep: jax.Array  # s
    litter_resistance: jax.Array = 0.  # s/m
    soil_evaporation_beta: jax.Array = 1.
    soil_vapor_resistance: jax.Array = 0.  # alternative SL14 resistance, s/m
    ground_radiative_temperature: jax.Array | None = None  # optional mixed-surface fourth-power equivalent, K
    energy_source: jax.Array = 0.  # W/m2, e.g. precipitation/root sensible heat
    account_snow_storage: bool = False  # intercepted snow latent storage, zero sensible capacity
    ground_evaporation_limit: jax.Array | None = None  # mm/s; positive vapor supply cap
    transpiration_enthalpy: jax.Array = 0.  # J/kg, root-water sensible heat into canopy
    ground_tiles: GroundTiles | None = None


class CanopyExchange(NamedTuple):
    net_longwave: jax.Array  # W/m2, positive into canopy
    sensible_heat: jax.Array  # W/m2, positive canopy -> canopy air
    latent_heat: jax.Array  # W/m2, evaporation positive, dew negative
    evaporation: jax.Array  # kg/m2/s, includes transpiration
    transpiration: jax.Array  # kg/m2/s, nonnegative
    wet_evaporation: jax.Array  # evaporation - transpiration, may be dew
    mixed_air_temperature: jax.Array  # K, conductance-weighted canopy air
    mixed_air_humidity: jax.Array  # kg/kg
    humidity_residual: jax.Array  # supplied qair - mixed qair
    energy_residual: jax.Array  # SW + net LW - sensible - latent, W/m2
    sensible_limit_correction: jax.Array  # W/m2; host excess-water energy transfer
    valid: jax.Array


def canopy_exchange(temperature, canopy_humidity, stomatal_resistance,
                    inputs: CanopyEnergyInputs, transfer: CanopyTransfer,
                    constants=EnergyConstants(), *, soil_evaporation_model="beta") -> CanopyExchange:
    """Evaluate exact nonlinear fluxes for trial canopy T and canopy-air q.

    FATES supplies one patch stomatal resistance for both sun and shade, which
    simplifies the host's rppdry expression. Dry transpiration is gated by
    btran>1e-10; wet evaporation is capped by stores/timestep. Dew uses full
    conductance and bypasses beta/SL14 soil limitation as in the host. Root
    convergence requires both energy and canopy humidity residuals to vanish.
    """
    x,c = inputs,constants
    rb = transfer.boundary_resistance
    area = x.exposed_lai+x.exposed_sai
    qs,_ = saturation_specific_humidity(temperature,x.pressure)
    ga,gl,gg = 1./transfer.heat_above,area/rb,1./transfer.heat_below
    boundary=None
    ground_temperature=x.ground_temperature
    ground_emissivity=x.ground_emissivity
    ground_humidity=x.ground_humidity
    if x.ground_tiles is not None:
        boundary=tile_boundary(x.ground_tiles,transfer,canopy_humidity,x.air_density,model=soil_evaporation_model)
        ground_temperature=boundary.temperature
        ground_emissivity=boundary.emissivity
        ground_humidity=boundary.vapor_source/jnp.where(boundary.vapor_conductance>0.,boundary.vapor_conductance,1.)
    heat_total = ga+gl+gg
    mixed_t = (ga*x.air_temperature+gl*temperature+gg*ground_temperature)/heat_total
    h = x.air_density*c.air_heat_capacity*gl*(temperature-mixed_t)
    dry = (1.-x.wet_fraction)*x.exposed_lai/jnp.where(area>0.,area,1.)
    dry_potential = jnp.where(x.btran>1e-10,dry*rb/(rb+stomatal_resistance),0.)
    potential = x.air_density*area/rb*(qs-canopy_humidity)
    store = x.liquid_water+x.snow_water
    evaporating = potential>0.
    cap = dry_potential+store/x.timestep/jnp.where(evaporating,potential,1.)
    rpp = jnp.where(evaporating,jnp.minimum(dry_potential+x.wet_fraction,cap),1.)
    gaq = 1./transfer.vapor_above
    glq = area/rb*rpp
    dew_ground = x.ground_humidity-canopy_humidity<0.
    if soil_evaporation_model=="beta":
        ggq = jnp.where(dew_ground,1.,x.soil_evaporation_beta)/(transfer.vapor_below+x.litter_resistance)
    elif soil_evaporation_model=="resistance":
        ggq = jnp.where(dew_ground,1./(transfer.vapor_below+x.litter_resistance),
                        1./(transfer.vapor_below+x.soil_vapor_resistance))
    else:
        raise ValueError(f'unsupported soil evaporation model: {soil_evaporation_model}')
    if x.ground_evaporation_limit is not None:
        potential_ground=x.air_density*jnp.maximum(x.ground_humidity-canopy_humidity,0.)
        ggq=jnp.where(dew_ground,ggq,jnp.minimum(ggq,x.ground_evaporation_limit/jnp.maximum(potential_ground,1e-30)))
    if boundary is None:
        mixed_q = (gaq*x.air_humidity+glq*qs+ggq*x.ground_humidity)/(gaq+glq+ggq)
    else:
        mixed_q=(gaq*x.air_humidity+glq*qs+boundary.vapor_source)/(gaq+glq+boundary.vapor_conductance)
    potential_final = x.air_density*area/rb*(qs-mixed_q)
    transpiration = jnp.where(potential_final>0.,potential_final*dry_potential,0.)
    unbounded_evaporation = rpp*potential_final
    excess = jnp.maximum(0.,unbounded_evaporation-transpiration-store/x.timestep)
    evaporation = jnp.minimum(unbounded_evaporation,transpiration+store/x.timestep)
    correction = c.latent_heat*excess
    sensible = h+correction
    emissivity = x.canopy_emissivity
    air_lw = emissivity*(1.+(1.-emissivity)*(1.-ground_emissivity))*x.incoming_longwave
    veg_lw = -(2.-emissivity*(1.-ground_emissivity))*emissivity*c.stefan_boltzmann
    ground_t = ground_temperature if x.ground_radiative_temperature is None else x.ground_radiative_temperature
    if boundary is not None:ground_t=boundary.radiative_temperature
    net_lw = air_lw+veg_lw*temperature**4+emissivity*ground_emissivity*c.stefan_boltzmann*ground_t**4
    latent = c.latent_heat*evaporation
    water=update_canopy_water(x.liquid_water,x.snow_water,evaporation-transpiration,x.timestep,temperature)
    storage=jnp.where(x.account_snow_storage,-333700.*(water.snow-x.snow_water)/x.timestep,0.)
    residual = x.absorbed_shortwave+net_lw+x.energy_source+transpiration*x.transpiration_enthalpy-sensible-latent-storage
    valid = transfer.valid & (area>0.)
    if boundary is not None:valid &= boundary.valid
    for value in (temperature,x.air_temperature,ground_temperature,ground_t,x.pressure,
                  x.air_density,x.timestep,stomatal_resistance):
        valid &= jnp.isfinite(value)&(value>0.)
    for value in (x.air_humidity,ground_humidity,canopy_humidity):
        valid &= jnp.isfinite(value)&(value>=0.)&(value<1.)
    for value in (x.exposed_lai,x.exposed_sai,x.liquid_water,x.snow_water,
                  x.litter_resistance,x.soil_vapor_resistance,x.absorbed_shortwave,x.incoming_longwave):
        valid &= jnp.isfinite(value)&(value>=0.)
    for value in (x.canopy_emissivity,ground_emissivity,x.wet_fraction,x.btran,x.soil_evaporation_beta):
        valid &= jnp.isfinite(value)&(value>=0.)&(value<=1.)
    for value in c:
        valid &= jnp.isfinite(value)&(value>0.)
    valid &= jnp.isfinite(x.energy_source)&jnp.isfinite(x.transpiration_enthalpy)
    if x.ground_evaporation_limit is not None:
        valid &= jnp.isfinite(x.ground_evaporation_limit)&(x.ground_evaporation_limit>=0.)
    valid &= jnp.isfinite(residual)&jnp.isfinite(mixed_q)&jnp.isfinite(sensible)&jnp.isfinite(evaporation)
    return CanopyExchange(net_lw,sensible,latent,evaporation,transpiration,
        evaporation-transpiration,mixed_t,mixed_q,canopy_humidity-mixed_q,
        residual,correction,valid)


def update_canopy_water(liquid, snow, wet_evaporation, timestep, temperature) -> CanopyWater:
    """Host phase-priority canopy-store update; one update per converged solve.

    Positive wet evaporation removes intercepted water; negative values deposit
    dew/frost. Liquid is depleted first above freezing, snow first below it.
    The caller must ensure evaporation does not exceed total available stores.
    """
    loss = wet_evaporation*timestep
    warm_liquid = jnp.maximum(0.,liquid-loss)
    warm_snow = jnp.where(loss>liquid,jnp.maximum(0.,snow+liquid-loss),snow)
    cold_snow = jnp.maximum(0.,snow-loss)
    cold_liquid = jnp.where(loss>snow,liquid+snow-loss,liquid)
    return CanopyWater(jnp.where(temperature>273.15,warm_liquid,cold_liquid),
                       jnp.where(temperature>273.15,warm_snow,cold_snow))


class CanopyEnergySolution(NamedTuple):
    temperature: jax.Array
    canopy_humidity: jax.Array
    exchange: CanopyExchange
    water: CanopyWater
    converged: jax.Array
    iterations: jax.Array


def _solve_two_by_two(linear_map,y):
    """Independent 2x2 patch Jacobians, used for Newton and implicit tangents."""
    one = jnp.ones_like(y[...,0])
    zero = jnp.zeros_like(one)
    column0 = linear_map(jnp.stack((one,zero),axis=-1))
    column1 = linear_map(jnp.stack((zero,one),axis=-1))
    matrix = jnp.stack((column0,column1),axis=-1)
    return jnp.linalg.solve(matrix,y[...,None])[...,0]


def canopy_input_shapes(inputs):
    """Batch shapes excluding the physical trailing tile axis."""
    shapes=[jnp.shape(x) for x in inputs if x is not None and not isinstance(x,GroundTiles)]
    if inputs.ground_tiles is not None:
        shapes.extend(jnp.shape(x)[:-1] for x in inputs.ground_tiles if x is not None)
    return tuple(shapes)


def solve_canopy_energy(inputs: CanopyEnergyInputs, transfer: CanopyTransfer,
                        stomatal_resistance, initial_temperature,
                        initial_humidity=None, constants=EnergyConstants(), *,
                        max_iterations=40, energy_tolerance=1e-5,
                        humidity_tolerance=1e-9, temperature_bounds=(230.,340.),
                        soil_evaporation_model="beta") -> CanopyEnergySolution:
    """Solve T and canopy-air q with a differentiable physiology callback.

    ``stomatal_resistance(T,q)`` returns patch resistance in s/m, recalculating
    capacities, respiration, gas constants and photosynthesis at each trial.
    The callable must couple patches independently. It is static for jit.
    Nonlinear iterations are clipped Newton steps; the converged root receives
    an implicit gradient through both temperature and humidity. Trial q is
    scaled to g/kg for numerical conditioning. Check converged before using
    the solution or its proposed water stores. No store is mutated by this API.
    """
    if max_iterations<1:
        raise ValueError('max_iterations must be positive')
    if energy_tolerance<=0. or humidity_tolerance<=0.:
        raise ValueError('solver tolerances must be positive')
    lo,hi = temperature_bounds
    # This window is a numerical guard, not source physics: CanopyFluxesMod
    # has no temperature bound, only a 1 K Newton step limit. It limits the
    # trial state; the returned root must still satisfy the energy and
    # humidity tolerances and lie strictly inside the window. The default
    # is unchanged; callers may explicitly request a wider dry-canopy
    # recovery, up to the 350 K cap used by driver/fractional_land.py.
    if not (150.<lo<hi<=350.):
        raise ValueError('temperature bounds must lie between 150 and 350 K')
    initial_ground_q=inputs.ground_humidity
    if inputs.ground_tiles is not None:
        tiles=inputs.ground_tiles
        initial_ground_q=jnp.sum(tiles.fraction*jnp.where(tiles.fraction>0.,tiles.humidity,0.),axis=-1)
    humidity = (inputs.air_humidity+initial_ground_q)*.5 if initial_humidity is None else initial_humidity
    shape = jnp.broadcast_shapes(jnp.shape(initial_temperature),jnp.shape(humidity),
                                *canopy_input_shapes(inputs),
                                *(jnp.shape(x) for x in transfer))
    initial = jnp.stack((jnp.broadcast_to(initial_temperature,shape),
                         1000.*jnp.broadcast_to(humidity,shape)),axis=-1)
    def residual(state):
        t,q = state[...,0],state[...,1]/1000.
        rs = stomatal_resistance(t,q)
        flux = canopy_exchange(t,q,rs,inputs,transfer,constants,soil_evaporation_model=soil_evaporation_model)
        return jnp.stack((flux.energy_residual,1000.*flux.humidity_residual),axis=-1)
    def solve(f,guess):
        # Once a patch's state is converged the masked update is the identity;
        # stop rather than repeating the physiology evaluation for it.
        def body(carry):
            state,done,count = carry
            value,linear = jax.linearize(f,state)
            delta = _solve_two_by_two(linear,-value)
            done = (jnp.abs(value[...,0])<=energy_tolerance)&(jnp.abs(value[...,1])<=1000.*humidity_tolerance)
            step = jnp.stack((jnp.clip(delta[...,0],-2.,2.),jnp.clip(delta[...,1],-2.,2.)),axis=-1)
            proposal = state+step
            proposal = jnp.stack((jnp.clip(proposal[...,0],lo,hi),jnp.clip(proposal[...,1],0.,100.)),axis=-1)
            return (jnp.where(done[...,None],state,proposal),done,
                    count+(~done).astype(state.dtype))
        def unfinished(carry):
            _,done,count = carry
            return jnp.any((count<max_iterations)&~done)
        state,_,iterations = jax.lax.while_loop(unfinished,body,
            (guess,jnp.zeros(shape,bool),jnp.zeros(shape,dtype=guess.dtype)))
        return state,iterations
    # Root derivatives are independent of the clipped iteration path.
    state,iterations = jax.lax.custom_root(residual,initial,solve,_solve_two_by_two,has_aux=True)
    t,q = state[...,0],state[...,1]/1000.
    rs = stomatal_resistance(t,q)
    flux = canopy_exchange(t,q,rs,inputs,transfer,constants,soil_evaporation_model=soil_evaporation_model)
    converged = (flux.valid & (jnp.abs(flux.energy_residual)<=energy_tolerance)
                 & (jnp.abs(flux.humidity_residual)<=humidity_tolerance)
                 & (t>lo)&(t<hi))
    water = update_canopy_water(inputs.liquid_water,inputs.snow_water,flux.wet_evaporation,inputs.timestep,t)
    return CanopyEnergySolution(t,q,flux,water,converged,iterations.astype(jnp.int32))
