"""Prescribed-state ground exchange feeding the first soil column boundary."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class GroundExchange(NamedTuple):
    sensible_heat: jax.Array  # W/m2, ground -> canopy air
    evaporation: jax.Array  # mm/s, signed ground -> canopy air
    net_longwave: jax.Array  # W/m2, positive into ground
    soil_heat: jax.Array  # net non-advective boundary flux into soil
    valid: jax.Array


def ground_exchange(ground_temperature,ground_humidity,canopy_temperature,
                     canopy_air_temperature,canopy_humidity,transfer,
                     absorbed_shortwave,incoming_longwave,air_density,
                     canopy_emissivity,ground_emissivity,*,litter_resistance=0.,
                     soil_beta=1.,soil_resistance=0.,soil_evaporation_model='beta',
                     heat_capacity_air=1004.64,latent_heat=2.501e6,stefan_boltzmann=5.67e-8,
                     evaporation_limit=None):
    """Snow/pond-free host ground heat, vapor resistance and longwave terms.

    Consumes converged canopy conditions. The ground is fixed during the
    canopy solve; this provides the boundary for a sequential soil advance.
    Infiltration/runoff and interception are separate caller responsibilities.
    """
    sensible=air_density*heat_capacity_air/transfer.heat_below*(ground_temperature-canopy_air_temperature)
    dew=ground_humidity-canopy_humidity<0.
    if soil_evaporation_model=='beta':
        vapor=jnp.where(dew,1.,soil_beta)/(transfer.vapor_below+litter_resistance)
    elif soil_evaporation_model=='resistance':
        vapor=jnp.where(dew,1./(transfer.vapor_below+litter_resistance),1./(transfer.vapor_below+soil_resistance))
    else:raise ValueError('unsupported soil evaporation model')
    evaporation=air_density*vapor*(ground_humidity-canopy_humidity)
    if evaporation_limit is not None:
        evaporation=jnp.minimum(evaporation,evaporation_limit)
    incoming=ground_emissivity*((1.-canopy_emissivity)*incoming_longwave
                               +canopy_emissivity*stefan_boltzmann*canopy_temperature**4)
    net=incoming-ground_emissivity*stefan_boltzmann*ground_temperature**4
    heat=absorbed_shortwave+net-sensible-latent_heat*evaporation
    valid=transfer.valid&jnp.isfinite(heat)&jnp.isfinite(evaporation)&jnp.isfinite(sensible)
    for value in (ground_temperature,canopy_temperature,canopy_air_temperature,air_density):
        valid &= jnp.isfinite(value)&(value>0.)
    for value in (ground_humidity,canopy_humidity,canopy_emissivity,ground_emissivity,soil_beta):
        valid &= jnp.isfinite(value)&(value>=0.)&(value<=1.)
    valid &= (jnp.isfinite(absorbed_shortwave)&(absorbed_shortwave>=0.)&jnp.isfinite(incoming_longwave)&(incoming_longwave>=0.)
              &jnp.isfinite(litter_resistance)&(litter_resistance>=0.)&jnp.isfinite(soil_resistance)&(soil_resistance>=0.))
    if evaporation_limit is not None:valid &= jnp.isfinite(evaporation_limit)&(evaporation_limit>=0.)
    return GroundExchange(sensible,evaporation,net,heat,valid)
