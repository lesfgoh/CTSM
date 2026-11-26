"""Enthalpy equilibrium for unresolved snow sharing top-soil temperature."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .phase_change import decode_enthalpy,enthalpy,supercooled_liquid,FREEZING,LATENT_FUSION,CP_ICE,CP_WATER
from ..state.hydrology import SnowState


class UnresolvedSnowPhase(NamedTuple):
    temperature: jax.Array
    liquid: jax.Array  # SOIL water only
    ice: jax.Array  # SOIL ice only
    snow_ice: jax.Array  # unresolved ice outside soil pore volume
    snow_enthalpy: jax.Array
    meltwater: jax.Array  # mm exported to surface routing, at freezing
    energy_residual: jax.Array
    valid: jax.Array


class SnowPoreEquilibrium(NamedTuple):
    phase: UnresolvedSnowPhase
    excess_water: jax.Array  # mm, soil liquid exported to surface
    excess_enthalpy: jax.Array  # J/m2, at the final shared temperature
    water_residual: jax.Array
    valid: jax.Array


def decode_saturated_unresolved_snow(soil_water,snow_water,energy,dry_capacity,
        porosity,thickness,saturated_suction,exponent):
    """Joint CH phase/pore equilibrium after snow liquid enters top soil.

    Retain at most the available pore volume; export only liquid, with its
    sensible enthalpy at the equilibrium temperature. Below freezing, the
    CH unfrozen-water bound and ice density set retained water jointly.
    Snow ice remains outside soil pores; its meltwater leaves at freezing.
    This conservative equilibrium extension is distinct from host ordering.
    """
    total,snow,energy,dry,poro,dz,suction,b=jnp.broadcast_arrays(
        soil_water,snow_water,energy,dry_capacity,porosity,thickness,saturated_suction,exponent)
    total,snow,energy,dry,poro,dz,suction,b=(x.astype(jnp.result_type(x,1.))
        for x in (total,snow,energy,dry,poro,dz,suction,b))
    volume=poro*dz
    cold=energy < -LATENT_FUSION*snow
    # Solve in unfrozen pore-water fraction. Near the liquidus, one
    # temperature ULP can change latent energy by more than the heat budget
    # tolerance; reconstructing liquid from the rounded T loses precision.
    capacity=1000.*volume
    upper=jnp.maximum(jnp.minimum(total/capacity,1.),1e-12)
    def temperature_at(fraction):
        psi=suction*fraction**(-b)
        return FREEZING/(1.+9.80616*psi/(1000.*LATENT_FUSION))
    def partition_fraction(fraction):
        liquid=jnp.minimum(total,capacity*fraction)
        ice=jnp.minimum(jnp.maximum(total-liquid,0.),917.*jnp.maximum(volume-liquid/1000.,0.))
        excess=jnp.maximum(total-liquid-ice,0.)
        return liquid,ice,excess
    critical_t=temperature_at(upper)
    critical=enthalpy(critical_t,total,0.,dry)+enthalpy(critical_t,0.,snow)
    bound_active=cold&(energy<critical)
    psi180=LATENT_FUSION*(FREEZING-180.)/(9.80616*180.)*1000.
    lower=jnp.minimum((psi180/suction)**(-1./b),upper)
    def energy_at(fraction):
        t=temperature_at(fraction)
        liquid,ice,excess=partition_fraction(fraction)
        return enthalpy(t,liquid,ice,dry+CP_WATER*excess)+enthalpy(t,0.,snow)
    target=jnp.where(bound_active,energy,energy_at(.5*(lower+upper)))
    def residual(fraction):return energy_at(fraction)-target
    def solve(fn,guess):
        del guess
        def bisect(_,bounds):
            lo,hi=bounds;mid=.5*(lo+hi);negative=fn(mid)<0.
            return jnp.where(negative,mid,lo),jnp.where(negative,hi,mid)
        lo,hi=jax.lax.fori_loop(0,60,bisect,(lower,upper))
        return .5*(lo+hi)
    tangent=lambda linear,y:y/linear(jnp.ones_like(y))
    fraction=jax.lax.custom_root(residual,.5*(lower+upper),solve,tangent)
    root_t=temperature_at(fraction)
    linear_t=FREEZING+(energy+LATENT_FUSION*snow)/(dry+CP_WATER*total+CP_ICE*snow)
    frozen_t=jnp.where(bound_active,root_t,linear_t)
    root_l,root_i,root_excess=partition_fraction(fraction)
    frozen_l=jnp.where(bound_active,root_l,jnp.minimum(total,capacity))
    frozen_i=jnp.where(bound_active,root_i,0.)
    frozen_excess=jnp.where(bound_active,root_excess,jnp.maximum(total-capacity,0.))
    warm=(energy>0.)|((snow==0.)&(energy==0.))
    warm_t=FREEZING+jnp.where(warm,energy,0.)/(dry+CP_WATER*total)
    temperature=jnp.where(cold,frozen_t,warm_t)
    liquid=jnp.where(cold,frozen_l,jnp.minimum(total,1000.*volume))
    ice=jnp.where(cold,frozen_i,0.)
    excess=jnp.where(cold,frozen_excess,jnp.maximum(total-1000.*volume,0.))
    snow_ice=jnp.where(cold,snow,jnp.clip(-energy/LATENT_FUSION,0.,snow))
    snow_energy=enthalpy(temperature,0.,snow_ice)
    exported=CP_WATER*excess*(temperature-FREEZING)
    budget=enthalpy(temperature,liquid,ice,dry)+snow_energy+exported-energy
    water=liquid+ice+excess-total
    valid=(jnp.isfinite(total)&(total>=0.)&jnp.isfinite(snow)&(snow>=0.)
        &jnp.isfinite(energy)&jnp.isfinite(dry)&(dry>0.)
        &jnp.isfinite(poro)&(poro>0.)&(poro<1.)&jnp.isfinite(dz)&(dz>0.)
        &jnp.isfinite(suction)&(suction>0.)&jnp.isfinite(b)&(b>0.)
        &jnp.isfinite(temperature)&(temperature>=180.)&(temperature<=350.)
        &jnp.isfinite(liquid)&(liquid>=0.)&jnp.isfinite(ice)&(ice>=-1e-12)
        &jnp.isfinite(excess)&(excess>=-1e-12)
        &(liquid/1000.+ice/917.<=volume+1e-12)
        &jnp.isfinite(budget)&(jnp.abs(budget)<1e-5+1e-12*jnp.abs(energy))
        &jnp.isfinite(water)&(jnp.abs(water)<1e-10))
    phase=UnresolvedSnowPhase(temperature,liquid,ice,snow_ice,snow_energy,
        snow-snow_ice,budget,valid)
    return SnowPoreEquilibrium(phase,excess,exported,water,valid)


def decode_unresolved_snow(soil_water,snow_water,energy,dry_capacity,porosity,
                           thickness,saturated_suction,exponent):
    """Invert combined CH-soil and unresolved-snow enthalpy.

    Below freezing, all unresolved snow remains ice and contributes cp_ice*M
    to the shared heat capacity, as in SoilTemperatureMod. Soil retains CH
    supercooled water. At freezing, snow melts into a separate surface-water
    output. Above freezing, all snow has melted and the soil carries the
    remaining sensible heat. Soil water mass never includes that meltwater.

    Snow meltwater leaves at freezing with zero reference enthalpy. This
    equilibrium extension differs from the source's lagged phase adjustment.
    It requires the ordinary CH soil phase law, not an ambiguous allocation
    of ice between two isothermal water reservoirs.
    """
    total,snow,energy,dry,poro,dz,suction,b=jnp.broadcast_arrays(
        soil_water,snow_water,energy,dry_capacity,porosity,thickness,saturated_suction,exponent)
    cold=energy < -LATENT_FUSION*snow
    warm=(energy>0.)|((snow==0.)&(energy==0.))
    cold_energy=jnp.where(cold,energy+LATENT_FUSION*snow,-1.)
    warm_energy=jnp.where(warm,energy,1.)
    options=dict(model='clapp_hornberger',porosity=poro,thickness=dz,saturated_suction=suction,exponent=b)
    frozen=decode_enthalpy(total,cold_energy,dry+CP_ICE*snow,**options)
    thawed=decode_enthalpy(total,warm_energy,dry,**options)
    t=jnp.where(cold,frozen.temperature,jnp.where(warm,thawed.temperature,FREEZING))
    liquid=jnp.where(cold,frozen.liquid,total)
    ice=total-liquid
    snow_ice=jnp.where(cold,snow,jnp.where(warm,0.,jnp.clip(-energy/LATENT_FUSION,0.,snow)))
    snow_energy=enthalpy(t,0.,snow_ice)
    residual=enthalpy(t,liquid,ice,dry)+snow_energy-energy
    valid=(jnp.isfinite(snow)&(snow>=0.)&jnp.isfinite(total)&(total>=0.)
        &jnp.where(cold,frozen.valid,jnp.where(warm,thawed.valid,True))
        &jnp.isfinite(energy)&jnp.isfinite(dry)&(dry>0.)
        &jnp.isfinite(poro)&(poro>0.)&(poro<1.)&jnp.isfinite(dz)&(dz>0.)
        &jnp.isfinite(suction)&(suction>0.)&jnp.isfinite(b)&(b>0.)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-5+1e-12*jnp.abs(energy)))
    return UnresolvedSnowPhase(t,liquid,ice,snow_ice,snow_energy,snow-snow_ice,residual,valid)


def bulk_snow(state):
    """Column-area aggregate without adding a second snow mass pool."""
    from ..state.hydrology import SnowState,SnowLayers
    if isinstance(state,SnowLayers):
        return SnowState(*(jnp.sum(value,axis=-1) for value in state))
    return SnowState(*state)


def set_bulk_snow(state,bulk,mask):
    """Store unresolved snow in the first slot of padded snow, or in bulk."""
    from ..state.hydrology import SnowLayers
    if isinstance(state,SnowLayers):
        first=jax.nn.one_hot(0,state.water.shape[-1])
        return state._replace(**{name:jnp.where(jnp.asarray(mask)[...,None],
            jnp.asarray(value)[...,None]*first,old)
            for name,value,old in zip(state._fields,bulk,state)})
    return type(state)(*(jnp.where(mask,value,old) for value,old in zip(bulk,state)))


def select_snow(state,mask):
    """Keep a per-column subset; use zero stores for inactive columns."""
    from ..state.hydrology import SnowLayers
    m=jnp.asarray(mask)[...,None] if isinstance(state,SnowLayers) else jnp.asarray(mask)
    return type(state)(*(jnp.where(m,value,0.) for value in state))


class UnresolvedSnowInputs(NamedTuple):
    state: SnowState  # column area
    soil_heat_adjustment: jax.Array  # W/m2, makes canonical ice accounting exact
    vapor_enthalpy: jax.Array  # W/m2 transported outward with vapor mass
    valid: jax.Array


def prepare_unresolved_snow(state,snowfall,air_temperature,wind,vapor,vapor_temperature,timestep):
    """Add snowfall and signed vapor transport before shared soil heat/phase.

    Rain is routed separately. Keep the transient reservoir represented as
    pure ice at its pre-exchange mean temperature. Any difference between
    transported phase enthalpy and that canonical ice state is an explicit
    top-soil heat adjustment. This permits a full mass depletion or warm
    vapor trial without orphan latent energy in a zero-mass snow store.
    """
    from ..state.hydrology import SnowState
    from .snow import new_snow_density
    old,new,t,wind,q,tv,dt=jnp.broadcast_arrays(
        state.water,snowfall,air_temperature,wind,vapor,vapor_temperature,timestep)
    incoming=new*dt
    available=old+incoming
    energy=state.enthalpy+incoming*(CP_ICE*(jnp.minimum(t,FREEZING)-FREEZING)-LATENT_FUSION)
    reference=jnp.where(available>0.,energy/jnp.where(available>0.,available,1.),
        CP_ICE*(jnp.minimum(tv,FREEZING)-FREEZING)-LATENT_FUSION)
    reference=jnp.minimum(reference,-LATENT_FUSION)
    mass=jnp.maximum(available-jnp.maximum(q,0.)*dt,0.)-jnp.minimum(q,0.)*dt
    hi=CP_ICE*(tv-FREEZING)-LATENT_FUSION
    hl=CP_WATER*(tv-FREEZING)
    transported=q*dt*jnp.where(tv<=FREEZING,hi,hl)
    final_energy=mass*reference
    adjustment=(energy-transported-final_energy)/dt
    depth=(state.depth+incoming/new_snow_density(t,wind))
    remaining=jnp.maximum(available-jnp.maximum(q,0.)*dt,0.)
    depth=depth*remaining/jnp.where(available>0.,available,1.)
    depth=depth+jnp.maximum(-q*dt,0.)/new_snow_density(jnp.minimum(tv,FREEZING),wind)
    valid=(jnp.isfinite(old)&(old>=0.)&jnp.isfinite(state.enthalpy)
        &(state.enthalpy<=-LATENT_FUSION*old+1e-8)
        &((old>0.)|(state.enthalpy==0.))&jnp.isfinite(state.depth)&(state.depth>=old/917.-1e-12)
        &jnp.isfinite(new)&(new>=0.)&jnp.isfinite(t)&(t>=180.)&(t<=350.)
        &jnp.isfinite(tv)&(tv>=180.)&(tv<=350.)&jnp.isfinite(wind)&(wind>=0.)
        &jnp.isfinite(q)&jnp.isfinite(dt)&(dt>0.)&(jnp.maximum(q,0.)*dt<=available+1e-10)
        &jnp.isfinite(final_energy)&jnp.isfinite(adjustment)&jnp.isfinite(depth)&(depth>=mass/917.-1e-12))
    return UnresolvedSnowInputs(SnowState(mass,final_energy,depth),adjustment,transported/dt,valid)
