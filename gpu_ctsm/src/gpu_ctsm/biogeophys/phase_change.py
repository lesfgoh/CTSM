"""Mass/enthalpy conserving soil and snow phase equilibrium.

Enthalpy zero is liquid water and dry matrix at 273.15 K: ice contributes
-Lf*mass. Isothermal melting is analytic; optional CH supercooled soil liquid
uses the local Clapeyron/retention relation and an implicit inverse root.
This equilibrium solver differs from the host's lagged phase-adjustment order.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp

FREEZING=273.15
LATENT_FUSION=333700.
CP_WATER=4188.
CP_ICE=2117.27


class PhaseState(NamedTuple):
    temperature: jax.Array
    liquid: jax.Array
    ice: jax.Array
    energy_residual: jax.Array
    valid: jax.Array


def enthalpy(temperature,liquid,ice,dry_capacity=0.):
    return (dry_capacity+CP_WATER*liquid+CP_ICE*ice)*(temperature-FREEZING)-LATENT_FUSION*ice


def supercooled_liquid(temperature,total,porosity,thickness,saturated_suction,exponent,*,gravity=9.80616):
    """Source maximum unfrozen soil water at subfreezing T, kg/m2.

    The source's suction and soil-retention formula is preserved. Safe
    arguments keep unselected warm/frozen branches finite under AD.
    """
    cold=temperature<FREEZING
    suction=LATENT_FUSION*jnp.maximum(FREEZING-temperature,1e-12)/(gravity*temperature)*1000.
    retained=porosity*(suction/saturated_suction)**(-1./exponent)*thickness*1000.
    return jnp.where(cold,jnp.minimum(total,retained),total)


def source_soil_phase(temperature, liquid, ice, fact, timestep, *, porosity,
                      thickness, saturated_suction, exponent, surface_slope=0.):
    """CTSM normal soil ice adjustment after the sensible-temperature solve.

    ``fact`` is the native timestep divided by layer heat capacity. The
    effective surface flux derivative is zero for interior layers and already
    includes the exposed ground fraction at the top. This covers soil without
    snow or excess ice. The energy residual uses the native frozen coefficient.
    """
    unfrozen = supercooled_liquid(temperature, liquid + ice, porosity, thickness,
                                 saturated_suction, exponent)
    melt = (ice > 0.) & (temperature > FREEZING)
    freeze = (liquid > unfrozen) & (temperature < FREEZING)
    safe_fact = jnp.where(fact > 0., fact, 1.)
    stiffness = 1. / safe_fact - surface_slope
    safe_stiffness = jnp.where(stiffness > 0., stiffness, 1.)
    heat = stiffness * (temperature - FREEZING)
    mass = heat * timestep / LATENT_FUSION
    transfer = jnp.where(melt, jnp.minimum(ice, jnp.maximum(mass, 0.)),
                         jnp.where(freeze, jnp.maximum(unfrozen - liquid,
                                                       jnp.minimum(mass, 0.)), 0.))
    final_temperature = temperature - LATENT_FUSION * transfer / (
        safe_stiffness * jnp.where(timestep > 0., timestep, 1.))
    residual = (stiffness * (final_temperature - temperature) * timestep
                + LATENT_FUSION * transfer)
    valid = ((fact > 0.) & (timestep > 0.) & (stiffness > 0.) & (liquid >= 0.)
             & (ice >= 0.) & jnp.isfinite(final_temperature) & jnp.isfinite(residual))
    return PhaseState(final_temperature, liquid + transfer, ice - transfer, residual, valid)


def decode_enthalpy(total,energy,dry_capacity=0.,*,model='isothermal',
                     porosity=None,thickness=None,saturated_suction=None,exponent=None):
    """Invert equilibrium enthalpy, keeping all water and latent/sensible heat.

    CH parameters are required for model='clapp_hornberger'. A liquid-fraction
    root avoids temperature roundoff in near-liquidus latent energy. The inversion
    supports 180–350 K and returns valid=False if no root lies in that range.
    Empty pure snow (total=dry_capacity=0) can only hold zero enthalpy.
    """
    total,energy,dry=jnp.broadcast_arrays(total,energy,dry_capacity)
    total,energy,dry=[x.astype(jnp.result_type(x,1.)) for x in (total,energy,dry)]
    if model=='isothermal':
        ice=jnp.clip(-energy/LATENT_FUSION,0.,total)
        liquid=total-ice
        cold=FREEZING+(energy+LATENT_FUSION*total)/jnp.where(dry+CP_ICE*total>0.,dry+CP_ICE*total,1.)
        warm=FREEZING+energy/jnp.where(dry+CP_WATER*total>0.,dry+CP_WATER*total,1.)
        temperature=jnp.where(energy < -LATENT_FUSION*total,cold,jnp.where(energy>0.,warm,FREEZING))
    elif model=='clapp_hornberger':
        if any(v is None for v in (porosity,thickness,saturated_suction,exponent)):
            raise ValueError('CH phase inversion needs porosity, thickness, suction and exponent')
        total,energy,dry,porosity,thickness,saturated_suction,exponent=jnp.broadcast_arrays(
            total,energy,dry,porosity,thickness,saturated_suction,exponent)
        # Near the liquidus, a temperature ULP can imply more than 1e-5 J/m2
        # of latent heat. Invert in liquid fraction so latent mass, rather
        # than rounded temperature, determines the energy residual.
        safe_total=jnp.where(total>0.,total,1.)
        def temperature_at(fraction):
            ratio=fraction*safe_total/(1000.*porosity*thickness)
            suction=saturated_suction*ratio**(-exponent)
            return FREEZING/(1.+9.80616*suction/(1000.*LATENT_FUSION))
        liquidus=temperature_at(jnp.ones_like(total))
        critical=enthalpy(liquidus,total,0.,dry)
        cold=(total>0.)&(energy<critical)
        lower=supercooled_liquid(jnp.full_like(total,180.),safe_total,
            porosity,thickness,saturated_suction,exponent)/safe_total
        middle=.5*(lower+1.)
        dummy=enthalpy(temperature_at(middle),middle*safe_total,(1.-middle)*safe_total,dry)
        target=jnp.where(cold,energy,dummy)
        def residual(fraction):
            liq=fraction*safe_total
            return enthalpy(temperature_at(fraction),liq,safe_total-liq,dry)-target
        def solve(f,initial):
            del initial
            def bisect(_,bounds):
                lo,hi=bounds;mid=.5*(lo+hi);negative=f(mid)<0.
                return jnp.where(negative,mid,lo),jnp.where(negative,hi,mid)
            lo,hi=jax.lax.fori_loop(0,60,bisect,(lower,jnp.ones_like(lower)))
            return .5*(lo+hi)
        tangent=lambda linear,y:y/linear(jnp.ones_like(y))
        fraction=jax.lax.custom_root(residual,middle,solve,tangent)
        capacity=dry+CP_WATER*total
        warm=FREEZING+energy/jnp.where(capacity>0.,capacity,1.)
        temperature=jnp.where(cold,temperature_at(fraction),warm)
        liquid=jnp.where(cold,fraction*total,total)
        ice=total-liquid
    else:raise ValueError('phase model must be isothermal or clapp_hornberger')
    budget=enthalpy(temperature,liquid,ice,dry)-energy
    valid=(jnp.isfinite(total)&(total>=0.)&jnp.isfinite(energy)&jnp.isfinite(dry)&(dry>=0.)
        &jnp.isfinite(temperature)&(temperature>=180.)&(temperature<=350.)
        &jnp.isfinite(liquid)&(liquid>=0.)&jnp.isfinite(ice)&(ice>=0.)
        &jnp.isfinite(budget)&(jnp.abs(budget)<1e-5+1e-12*jnp.abs(energy)))
    if model=='clapp_hornberger':
        for value in (porosity,thickness,saturated_suction,exponent):valid &= jnp.isfinite(value)&(value>0.)
        valid &= porosity<1.
    return PhaseState(temperature,liquid,ice,budget,valid)
