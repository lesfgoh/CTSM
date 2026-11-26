"""CTSM surface-layer similarity functions and Zeng–Wang roughness.

Equations follow FrictionVelocityMod and CanopyFluxesMod. Scalar coefficients
are returned for the requested wind/heat/moisture heights; diagnostic 2m/10m
winds, dust and snow-dependent bare-soil roughness are outside this interface.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SurfaceGeometry(NamedTuple):
    displacement: jax.Array
    momentum_roughness: jax.Array
    heat_roughness: jax.Array
    vapor_roughness: jax.Array
    wind_height: jax.Array  # absolute above ground, m
    heat_height: jax.Array
    vapor_height: jax.Array
    valid: jax.Array


def roughness_zeng_wang(exposed_lai, exposed_sai, base_displacement,
                        base_roughness, ground_roughness, wind_height,
                        heat_height, vapor_height, *, height_reference,
                        critical_area=2., alpha=1.) -> SurfaceGeometry:
    """Host ZengWang2007 canopy-density blend, all lengths in metres.

    base_displacement/base_roughness are prescribed FATES structural outputs.
    height_reference='host_offset' adds displacement+roughness as in CTSM;
    'above_ground' keeps observed absolute heights. The choice is required.
    """
    area=jnp.minimum(exposed_lai+exposed_sai,critical_area)
    fraction=(1.-alpha*jnp.exp(-area))/(1.-alpha*jnp.exp(-critical_area))
    displacement=fraction*base_displacement
    roughness=jnp.exp(fraction*jnp.log(base_roughness)+(1.-fraction)*jnp.log(ground_roughness))
    if height_reference=='host_offset':
        wind_height=wind_height+roughness+displacement
        heat_height=heat_height+roughness+displacement
        vapor_height=vapor_height+roughness+displacement
    elif height_reference!='above_ground':
        raise ValueError('height_reference must be host_offset or above_ground')
    valid=jnp.isfinite(displacement)&jnp.isfinite(roughness)&(roughness>0.)
    for h in (wind_height,heat_height,vapor_height):
        valid &= jnp.isfinite(h)&(h-displacement>roughness)
    for value in (exposed_lai,exposed_sai,base_displacement):
        valid &= jnp.isfinite(value)&(value>=0.)
    valid &= (jnp.isfinite(base_roughness)&(base_roughness>0.)&jnp.isfinite(ground_roughness)&(ground_roughness>0.)
              &jnp.isfinite(critical_area)&(critical_area>0.)&jnp.isfinite(alpha)&(alpha>=0.)&(alpha<=1.))
    return SurfaceGeometry(displacement,roughness,roughness,roughness,wind_height,heat_height,vapor_height,valid)


def stability_momentum(zeta):
    """FrictionVelocityMod StabilityFunc1 for zeta<=0 (safely extended by 0)."""
    chi2=jnp.sqrt(1.-16.*jnp.minimum(zeta,0.))
    chi=jnp.sqrt(chi2)
    return 2.*jnp.log((1.+chi)*.5)+jnp.log((1.+chi2)*.5)-2.*jnp.arctan(chi)+jnp.pi*.5


def stability_scalar(zeta):
    """FrictionVelocityMod StabilityFunc2 for zeta<=0."""
    return 2.*jnp.log((1.+jnp.sqrt(1.-16.*jnp.minimum(zeta,0.)))*.5)


class MoninInitial(NamedTuple):
    effective_wind: jax.Array
    obukhov_length: jax.Array
    zeta: jax.Array
    valid: jax.Array


def initialize_monin(wind, virtual_temperature, virtual_temperature_difference,
                     reference_height, roughness, *, maximum_stable=.5, gravity=9.80616):
    """MoninObukIni; reference_height is height minus displacement (m)."""
    stable=virtual_temperature_difference>=0.
    um=jnp.where(stable,jnp.maximum(wind,.1),jnp.sqrt(wind**2+.5**2))
    rib=gravity*reference_height*virtual_temperature_difference/(virtual_temperature*um**2)
    stable_z=rib*jnp.log(reference_height/roughness)/(1.-5.*jnp.minimum(rib,.19))
    unstable_z=rib*jnp.log(reference_height/roughness)
    zeta=jnp.where(rib>=0.,jnp.clip(stable_z,.01,maximum_stable),jnp.clip(unstable_z,-100.,-.01))
    valid=(jnp.isfinite(wind)&(wind>=0.)&jnp.isfinite(virtual_temperature)&(virtual_temperature>0.)
           &jnp.isfinite(virtual_temperature_difference)&jnp.isfinite(reference_height)&jnp.isfinite(roughness)
           &(roughness>0.)&(reference_height>roughness)&(maximum_stable>=.01)&jnp.isfinite(zeta))
    return MoninInitial(um,reference_height/zeta,zeta,valid)


class SurfaceProfiles(NamedTuple):
    friction_velocity: jax.Array
    heat_coefficient: jax.Array
    vapor_coefficient: jax.Array
    valid: jax.Array


def _profile_denominator(height,roughness,inverse_length,*,momentum):
    zeta=height*inverse_length
    threshold=1.574 if momentum else .465
    psi=stability_momentum if momentum else stability_scalar
    # All four expressions are evaluated by JAX: keep unused branches finite.
    negative=jnp.minimum(zeta,-1e-12)
    negative_inv=jnp.minimum(inverse_length,-1e-12)
    positive=jnp.maximum(zeta,1e-12)
    positive_inv=jnp.maximum(inverse_length,1e-12)
    strong=jnp.log(-threshold/(negative_inv*roughness))-psi(-threshold)+psi(roughness*negative_inv)
    if momentum:
        strong=strong+1.14*((-negative)**.333-threshold**.333)
    else:
        strong=strong+.8*(threshold**(-.333)-(-negative)**(-.333))
    unstable=jnp.log(height/roughness)-psi(jnp.minimum(zeta,0.))+psi(roughness*jnp.minimum(inverse_length,0.))
    stable=jnp.log(height/roughness)+5.*zeta-5.*roughness*inverse_length
    strong_stable=(jnp.log(1./(positive_inv*roughness))+5.-5.*roughness*inverse_length
                   +5.*jnp.log(positive)+zeta-1.)
    return jnp.where(zeta < -threshold,strong,jnp.where(zeta<0.,unstable,jnp.where(zeta<=1.,stable,strong_stable)))


def surface_profiles(geometry: SurfaceGeometry, effective_wind, zeta, *, karman=.4):
    """FrictionVelocity wind/heat/moisture profiles; zeta uses wind height.

    Accepts neutral zeta=0 without an infinite Obukhov length. Strongly stable
    zeta>1 is supported for numerical/reference tests, although the default
    canopy feedback caps stable zeta at 0.5.
    """
    h=geometry.wind_height-geometry.displacement
    inverse=zeta/h
    dm=_profile_denominator(h,geometry.momentum_roughness,inverse,momentum=True)
    dh=_profile_denominator(geometry.heat_height-geometry.displacement,geometry.heat_roughness,inverse,momentum=False)
    dq=_profile_denominator(geometry.vapor_height-geometry.displacement,geometry.vapor_roughness,inverse,momentum=False)
    ustar=karman*effective_wind/dm
    heat,vapor=karman/dh,karman/dq
    valid=geometry.valid & jnp.isfinite(zeta)&jnp.isfinite(effective_wind)&(effective_wind>0.)&jnp.isfinite(karman)&(karman>0.)
    for rough,height in ((geometry.momentum_roughness,geometry.wind_height),
                         (geometry.heat_roughness,geometry.heat_height),(geometry.vapor_roughness,geometry.vapor_height)):
        valid &= jnp.isfinite(rough)&(rough>0.)&jnp.isfinite(height)&(height-geometry.displacement>rough)
    for d in (dm,dh,dq):
        valid &= jnp.isfinite(d)&(d>0.)
    return SurfaceProfiles(ustar,heat,vapor,valid)


class StabilityTarget(NamedTuple):
    zeta: jax.Array
    effective_wind: jax.Array
    virtual_temperature_scale: jax.Array
    valid: jax.Array


def stability_target(geometry,profiles,wind,air_temperature,canopy_air_temperature,
                     air_humidity,canopy_humidity,potential_temperature,*,
                     maximum_stable=.5,convective_height=1000.,convective_factor=1.,
                     karman=.4,gravity=9.80616):
    """CanopyFluxes virtual buoyancy, clipped zeta and convective wind update.

    potential_temperature corresponds to forc_th, distinct from thm used in
    sensible heat. No iteration-history sign-flip fallback is applied here.
    """
    virtual=potential_temperature*(1.+.61*air_humidity)
    ts=profiles.heat_coefficient*(air_temperature-canopy_air_temperature)
    qs=profiles.vapor_coefficient*(air_humidity-canopy_humidity)
    thvstar=ts*(1.+.61*air_humidity)+.61*potential_temperature*qs
    zraw=(geometry.wind_height-geometry.displacement)*karman*gravity*thvstar/(profiles.friction_velocity**2*virtual)
    stable=zraw>=0.
    zeta=jnp.where(stable,jnp.clip(zraw,.01,maximum_stable),jnp.clip(zraw,-100.,-.01))
    buoyancy=-gravity*profiles.friction_velocity*thvstar*convective_height/virtual
    # Source uses exponent .333, not the exact cube root.
    safe=jnp.where(buoyancy>0.,buoyancy,1.)
    convective=jnp.where(buoyancy>0.,convective_factor*safe**.333,0.)
    effective=jnp.where(stable,jnp.maximum(wind,.1),jnp.sqrt(wind**2+convective**2))
    valid=(profiles.valid&jnp.isfinite(zeta)&jnp.isfinite(effective)&(wind>=0.)
           &jnp.isfinite(potential_temperature)&(potential_temperature>0.)&(maximum_stable>=.01)
           &(convective_height>0.)&(convective_factor>=0.))
    return StabilityTarget(zeta,effective,thvstar,valid)
