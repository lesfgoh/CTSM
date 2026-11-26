"""SurfaceWaterMod microtopographic pond area and snow overlap adjustment."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax.scipy.special import erfc
from ..state.hydrology import SurfaceWater
from ..state.soil import SoilState


class SurfaceFractions(NamedTuple):
    pond: jax.Array
    pond_without_snow: jax.Array
    snow_albedo: jax.Array
    snow_flux: jax.Array
    bare_albedo: jax.Array
    bare_flux: jax.Array
    tiny_pond_to_soil: jax.Array  # mm/s, must be applied with its enthalpy
    water_level: jax.Array  # mm relative to mean microtopographic elevation
    storage_residual: jax.Array  # mm, inversion error for non-tiny stores
    valid: jax.Array


def surface_fractions(pond_water,micro_sigma,snow_water,snow_albedo,snow_flux,timestep,
                      *,iterations=40):
    """BulkDiag_FracH2oSfc ordinary-soil area formulas.

    micro_sigma is metres; water stores are mm. iterations=10 reproduces the
    host iteration count; 40 is the default to converge small nonzero ponds.
    The same Newton equation is used, with erfc avoiding cancellation in the
    Gaussian CDF's lower tail. AD differentiates the executed iteration path.
    An unconverged area estimate is invalid and exposes its storage residual.

    No state is mutated. At pond_water<=1e-8, the source sends the entire
    tiny store to top soil. Callers must transfer that water AND its heat;
    the fraction becoming zero is not authorization to discard the store.
    Snow albedo/flux fractions are inputs from the snow-cover model.
    """
    if iterations<1:raise ValueError('iterations must be positive')
    water,sigma,snow,albedo,flux,dt=jnp.broadcast_arrays(
        pond_water,micro_sigma,snow_water,snow_albedo,snow_flux,timestep)
    sigma=1000.*sigma
    wet=water>1e-8
    safe_sigma=jnp.where(sigma>0.,sigma,1.)
    target=jnp.where(wet,water,safe_sigma*.4)
    def evaluate(depth):
        z=depth/safe_sigma
        area=.5*erfc(-z/jnp.sqrt(2.))
        storage=depth*area+safe_sigma/jnp.sqrt(2.*jnp.pi)*jnp.exp(-.5*z*z)
        return storage,area
    def step(_,depth):
        storage,area=evaluate(depth)
        return depth-(storage-target)/jnp.maximum(area,1e-300)
    depth=jax.lax.fori_loop(0,iterations,step,jnp.zeros_like(target))
    storage,area=evaluate(depth)
    pond=jnp.where(wet,area,0.)
    no_snow=pond
    overlap=(albedo>1.-pond)&(snow>0.)
    shared=jnp.maximum(albedo+pond-1.,0.)
    pond=jnp.where(overlap&(pond>.01),pond-.5*shared,pond)
    albedo=jnp.where(overlap,1.-pond,albedo)
    flux=jnp.where(overlap,albedo,flux)
    residual=jnp.where(wet,storage-water,0.)
    transfer=jnp.where(wet,0.,water/dt)
    valid=(jnp.isfinite(water)&(water>=0.)&jnp.isfinite(sigma)&(sigma>0.)
        &jnp.isfinite(snow)&(snow>=0.)&jnp.isfinite(dt)&(dt>0.)
        &jnp.isfinite(snow_albedo)&(snow_albedo>=0.)&(snow_albedo<=1.)
        &jnp.isfinite(snow_flux)&(snow_flux>=0.)&(snow_flux<=1.)
        &jnp.isfinite(pond)&(pond>=0.)&(pond<=1.)
        &(albedo+pond<=1.+1e-12)&(flux+pond<=1.+1e-12)
        &jnp.isfinite(residual)&(jnp.abs(residual)<=1e-10+1e-10*water)
        &((snow>0.)|((albedo==0.)&(flux==0.))))
    return SurfaceFractions(pond,no_snow,albedo,flux,1.-pond-albedo,1.-pond-flux,
        transfer,jnp.where(wet,depth,0.),residual,valid)


class TinyPondTransfer(NamedTuple):
    surface: SurfaceWater
    soil: SoilState
    water: jax.Array  # transferred mm
    enthalpy: jax.Array  # transferred J/m2
    water_residual: jax.Array
    energy_residual: jax.Array
    valid: jax.Array


def transfer_tiny_pond(surface,soil,flux,timestep,top_dry_heat_capacity):
    """Apply the diagnosed tiny-pond flux and transport its sensible heat.

    Source UpdateState_TooSmallH2osfcToSoil changes pond and top-soil water.
    The heat extension mixes at fixed ice mass; the caller must subsequently
    check pore capacity and restore phase equilibrium when relevant. It is
    a staging result, not a complete land timestep.
    """
    water,energy,flux,dt,dry,old_t,old_liquid,ice=jnp.broadcast_arrays(
        surface.water,surface.enthalpy,flux,timestep,top_dry_heat_capacity,
        soil.temperature[...,0],soil.liquid[...,0],soil.ice[...,0])
    mass=flux*dt
    transferred=mass*energy/jnp.where(water>0.,water,1.)
    full=mass>=water
    remaining=jnp.where(full,0.,water-mass)
    remaining_energy=jnp.where(full,0.,energy-transferred)
    old_capacity=dry+4188.*old_liquid+2117.27*ice
    new_capacity=old_capacity+4188.*mass
    new_t=273.15+(old_capacity*(old_t-273.15)+transferred)/new_capacity
    shape=water.shape+(soil.temperature.shape[-1],)
    t,l,i=(jnp.broadcast_to(x,shape) for x in soil)
    new_soil=SoilState(t.at[...,0].set(new_t),l.at[...,0].add(mass),i)
    budget=remaining-water+new_soil.liquid[...,0]-old_liquid
    heat_budget=(remaining_energy-energy
        +new_capacity*(new_t-273.15)-old_capacity*(old_t-273.15))
    valid=(jnp.isfinite(water)&(water>=0.)&jnp.isfinite(energy)&(energy>=0.)
        &((water>0.)|(energy==0.))&jnp.isfinite(flux)&(flux>=0.)
        &jnp.isfinite(dt)&(dt>0.)&(mass<=water)&((flux==0.)|(water<=1e-8))
        &jnp.isfinite(dry)&(dry>0.)&jnp.isfinite(old_t)&(old_t>0.)
        &jnp.isfinite(old_liquid)&(old_liquid>=0.)&jnp.isfinite(ice)&(ice>=0.)
        &jnp.isfinite(new_t)&(new_t>0.)&jnp.isfinite(budget)&(jnp.abs(budget)<1e-10)
        &jnp.isfinite(heat_budget)&(jnp.abs(heat_budget)<1e-6))
    return TinyPondTransfer(SurfaceWater(remaining,remaining_energy),new_soil,mass,
        transferred,budget,heat_budget,valid)
