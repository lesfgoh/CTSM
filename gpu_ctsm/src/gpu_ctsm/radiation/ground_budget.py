"""Distinct source cached-optical and current-flux-area ground SW journals."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class GroundShortwaveBudget(NamedTuple):
    thermal_absorbed: jax.Array  # actual current soil/snow/pond flux-area mean
    optical_absorbed: jax.Array  # expected from the cached radiation response
    reconstructed_optical: jax.Array
    area_exchange: jax.Array  # signed source thermal-minus-optical reweighting
    optical_difference: jax.Array  # actual thermal minus supplied optical mean
    residual: jax.Array  # after the explicitly selected area accounting
    reconstruction_residual: jax.Array
    valid: jax.Array


def ground_shortwave_budget(absorbed,fraction,optical_absorbed,*,policy='strict',
                            cached_snow_fraction=None,tolerance=1e-6):
    """Verify ordinary-soil shortwave without changing albedos or absorption.

    absorbed/fraction have trailing soil,snow,pond axes. 'strict' requires
    thermal == optical, preserving the baseline unified budget. Explicit
    'source' follows SoilTemperature sabg_chk and BalanceCheck: cached fsa/fsr
    remain optical, but storage/SEB use CURRENT flux-area absorbed radiation.
    It independently reconstructs the cached mean using cached_snow_fraction
    and checks pond == soil (the source ordinary-soil optical branch).

    Source area_exchange=(current snow fraction - cached albedo fraction)*
    (snow absorption - soil absorption). This is a diagnostic numerical-area
    exchange, not new atmospheric radiation. Both journals must be reported;
    neither negative/invalid data nor a wrong optical mean is repaired.
    Policy is static configuration; JIT callers can close over it.
    """
    if policy not in ('strict','source'):raise ValueError('ground budget policy must be strict or source')
    absorbed,fraction=jnp.asarray(absorbed),jnp.asarray(fraction)
    if absorbed.shape[-1:]!=(3,) or fraction.shape[-1:]!=(3,):raise ValueError('three soil/snow/pond tiles required')
    batch=jnp.broadcast_shapes(absorbed.shape[:-1],fraction.shape[:-1],jnp.shape(optical_absorbed),
        () if cached_snow_fraction is None else jnp.shape(cached_snow_fraction),jnp.shape(tolerance))
    absorbed=jnp.broadcast_to(absorbed,batch+(3,));fraction=jnp.broadcast_to(fraction,batch+(3,))
    optical=jnp.broadcast_to(jnp.asarray(optical_absorbed),batch)
    tolerance=jnp.broadcast_to(jnp.asarray(tolerance),batch)
    thermal=jnp.sum(fraction*absorbed,axis=-1)
    valid=jnp.all(jnp.isfinite(absorbed)&(absorbed>=0),axis=-1)&\
        jnp.all(jnp.isfinite(fraction)&(fraction>=0)&(fraction<=1),axis=-1)&\
        (jnp.abs(jnp.sum(fraction,axis=-1)-1.)<=1e-12)&jnp.isfinite(optical)&(optical>=0)&\
        jnp.isfinite(tolerance)&(tolerance>0)
    if policy=='source':
        if cached_snow_fraction is None:raise ValueError('source budget requires cached snow albedo fraction')
        old=jnp.broadcast_to(jnp.asarray(cached_snow_fraction),batch)
        reconstructed=(1.-old)*absorbed[...,0]+old*absorbed[...,1]
        exchange=(fraction[...,1]-old)*(absorbed[...,1]-absorbed[...,0])
        valid=valid&jnp.isfinite(old)&(old>=0)&(old<=1)&\
            (jnp.abs(absorbed[...,2]-absorbed[...,0])<=tolerance)
    else:
        reconstructed=optical
        exchange=jnp.zeros_like(thermal)
    residual=thermal-optical-exchange
    reconstruction=reconstructed-optical
    valid=valid&jnp.isfinite(residual)&(jnp.abs(residual)<=tolerance)&\
        jnp.isfinite(reconstruction)&(jnp.abs(reconstruction)<=tolerance)
    return GroundShortwaveBudget(thermal,optical,reconstructed,exchange,thermal-optical,
                                 residual,reconstruction,valid)
