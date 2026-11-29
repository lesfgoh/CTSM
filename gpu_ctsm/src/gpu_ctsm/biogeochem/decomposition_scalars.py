"""Pinned vertical CENTURYKoven2013 environmental scalars, not a soil solver."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SoilPotential(NamedTuple):
    value: jax.Array  # MPa, the HLM soil-BGC boundary, distinct from root suction mm
    valid: jax.Array


class DecompositionScalarParameters(NamedTuple):
    q10: jax.Array
    frozen_q10: jax.Array
    minimum_potential: jax.Array  # MPa, minpsi_hr parameter
    maximum_potential: jax.Array  # MPa, maxpsi_hr parameter
    depth_efolding: jax.Array  # m
    minimum_oxygen: jax.Array
    normalization_temperature: jax.Array = 15.  # degC, pinned default


class DecompositionScalars(NamedTuple):
    temperature: jax.Array
    moisture: jax.Array
    oxygen: jax.Array
    depth: jax.Array
    valid: jax.Array


class SurfaceProfile(NamedTuple):
    value: jax.Array  # normalized mass fractions, trailing decomposition-layer axis
    valid: jax.Array


# FatesSoilBGCFluxMod:FluxIntoLitterPools parameter ``surfprof_exp`` (1/m).
SURFACE_PROFILE_EXPONENT = 10.


def surface_decomposition_profile(decomp_thickness, *, exponent=SURFACE_PROFILE_EXPONENT):
    """Source surface-litter distribution over decomposition layers.

    ``FatesSoilBGCFluxMod:FluxIntoLitterPools`` walks each effective layer from
    its top edge, accumulating half the layer thickness to reach the midpoint
    and the other half to reach the bottom. It assigns
    ``exp(-surfprof_exp*z_midpoint)*dz`` and normalizes the sum. The result is
    the authoritative profile used both for aboveground/seed surface additions
    and for the returned boundary diagnostic. ``decomp_thickness`` is the
    effective decomposition-layer thickness in metres.
    """
    dz=jnp.asarray(decomp_thickness)
    if dz.ndim<1 or dz.shape[-1]<1:raise ValueError('nonempty decomposition-layer thickness required')
    midpoint=jnp.cumsum(dz,axis=-1)-.5*dz
    profile=jnp.exp(-exponent*midpoint)*dz
    total=jnp.sum(profile,axis=-1)
    value=profile/jnp.where(total>0.,total,1.)[...,None]
    valid=(jnp.all(jnp.isfinite(dz)&(dz>0.),axis=-1)
        &jnp.isfinite(total)&(total>0.)
        &jnp.all(jnp.isfinite(value)&(value>=0.),axis=-1))
    return SurfaceProfile(value,valid)


def decomposition_soil_potential(liquid,thickness,porosity,saturated_suction,exponent):
    """HydrologyNoDrainageMod soilpsi producer; liquid kg/m2, suction input mm.

    Source saturation floor is .001, with no upper saturation cap. Source
    -9.8e-6 converts head mm to MPa, then bounds soilpsi to [-15,0]. Zero
    liquid uses -15 MPa. These are physical source bounds, not pool repairs.
    """
    water,dz,phi,suction,b=jnp.broadcast_arrays(*(jnp.asarray(x) for x in
        (liquid,thickness,porosity,saturated_suction,exponent)))
    vwc=water/jnp.where(dz>0.,dz*1000.,1.)
    saturation=jnp.maximum(vwc/jnp.where(phi>0.,phi,1.),.001)
    psi=suction*(-9.8e-6)*saturation**(-b)
    value=jnp.where(water>0.,jnp.clip(psi,-15.,0.),-15.)
    valid=jnp.all(jnp.isfinite(water)&(water>=0.)&jnp.isfinite(dz)&(dz>0.)
        &jnp.isfinite(phi)&(phi>0.)&(phi<=1.)&jnp.isfinite(suction)&(suction>0.)
        &jnp.isfinite(b)&(b>0.)&jnp.isfinite(value),axis=-1)
    return SoilPotential(value,valid)


def _century(temperature):
    return 11.75+(29.7/jnp.pi)*jnp.arctan(jnp.pi*.031*(temperature-15.4))


def vertical_decomposition_scalars(temperature,potential,depth,parameters,*,temperature_mode='q10',
        normalize_q10=True,use_methane=False,anoxia=False,oxygen_stress=None):
    """Selected vertical-soil branch of decomp_rate_constants_bgc.

    Trailing axis is decomposition layer; scalar parameters carry batch axes.
    Default Q10 is normalized to the CENTURY response at 15 C. Literal
    CENTURY temperature response is an explicit alternative with normalization
    disabled. The nonvertical/root-weighted branch and full cascade are not
    implemented here. This returns the uncapped HLM temperature/moisture
    scalars; FATES fragmentation separately clips their product to [0,1].
    """
    if temperature_mode not in ('q10','century'):raise ValueError('temperature mode must be q10 or century')
    if temperature_mode=='century' and normalize_q10:raise ValueError('CENTURY response and Q10 normalization cannot both be enabled')
    if anoxia and not use_methane:raise ValueError('source anoxia requires methane')
    if anoxia and oxygen_stress is None:raise ValueError('provide oxygen stress for anoxia')
    t,psi,z=jnp.broadcast_arrays(jnp.asarray(temperature),jnp.asarray(potential),jnp.asarray(depth))
    p=parameters
    q,cold,dry,wet,efold,minimum,reference=(jnp.asarray(x)[...,None] for x in p)
    if temperature_mode=='q10':
        thermal=jnp.where(t>=273.15,q**((t-(273.15+25.))/10.),
            q**(-25./10.)*cold**((t-273.15)/10.))
    else:thermal=jnp.maximum(_century(t-273.15)/_century(30.),.01)
    if normalize_q10:
        normalization=(_century(reference)/_century(30.))/(q**((reference-25.)/10.))
        thermal=thermal*normalization
    psi=jnp.minimum(psi,wet)
    moist=psi>dry
    safe_dry=jnp.where(dry<wet,dry,-15.)
    safe_wet=jnp.where(wet<0.,wet,-.01)
    safe_psi=jnp.where(moist,psi,safe_wet)
    moisture=jnp.where(moist,jnp.log(safe_dry/safe_psi)/jnp.log(safe_dry/safe_wet),0.)
    oxygen=jnp.ones_like(t)
    valid_oxygen=jnp.ones_like(t,dtype=bool)
    if anoxia:
        stress=jnp.broadcast_to(oxygen_stress,t.shape)
        oxygen=jnp.maximum(stress,minimum)
        valid_oxygen=jnp.isfinite(stress)&(stress>=0.)
    attenuation=jnp.exp(-z/jnp.where(efold>0.,efold,1.))
    valid=jnp.all(jnp.isfinite(t)&(t>0.)&jnp.isfinite(potential)&(jnp.asarray(potential)<=0.)
        &jnp.isfinite(z)&(z>=0.)&jnp.isfinite(q)&(q>0.)&jnp.isfinite(cold)&(cold>0.)
        &jnp.isfinite(dry)&jnp.isfinite(wet)&(dry<wet)&(wet<0.)&jnp.isfinite(efold)&(efold>0.)
        &jnp.isfinite(minimum)&(minimum>=0.)&(minimum<=1.)&jnp.isfinite(reference)&valid_oxygen
        &jnp.isfinite(thermal)&(thermal>=0.)&jnp.isfinite(moisture)&(moisture>=0.)&(moisture<=1.)
        &jnp.isfinite(oxygen)&(oxygen>=0.)&jnp.isfinite(attenuation),axis=-1)
    return DecompositionScalars(thermal,moisture,oxygen,attenuation,valid)
