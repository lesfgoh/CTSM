"""Snow microphysical memory carried with accepted thermal land records."""
from typing import NamedTuple
import jax


class SnowOpticalMemory(NamedTuple):
    radius: jax.Array  # (...,capacity), zero in inactive resolved slots
    aerosol: jax.Array  # (...,capacity,8), extensive column masses kg/m2
    unresolved_radius: jax.Array


def cold_snow_optical_memory(active,minimum_radius,*,unresolved_snow_water=0.):
    """Source WaterDiagnosticBulk/Aerosol cold optical stores on explicit layers.

    Resolved radii use snw_rds_min, inactive resolved slots and aerosols zero.
    Unresolved-only snow starts at snw_rds_min; snow-free columns retain zero
    radius, as in InitBulkCold. No snow mass or forcing is initialized here.
    """
    import jax.numpy as jnp
    active=jnp.asarray(active,bool)
    if active.ndim<1 or active.shape[-1]<1:raise ValueError('positive snow capacity required')
    minimum=jnp.broadcast_to(jnp.asarray(minimum_radius,dtype=jnp.result_type(minimum_radius,1.)),active.shape[:-1])
    return SnowOpticalMemory(jnp.where(active,minimum[...,None],0.),
        jnp.zeros(active.shape+(8,),dtype=minimum.dtype),
        jnp.where(~jnp.any(active,axis=-1)&(jnp.asarray(unresolved_snow_water)>0),minimum,0.))


class EvolvingSnowMemory(NamedTuple):
    optics: SnowOpticalMemory
    temperature: jax.Array  # last source topology T, diagnostic, not another energy store
    liquid_fraction: jax.Array  # source phase diagnostic, total water is in land.snow
    active: jax.Array
