"""CTSM CanopyFluxes transfer resistances with prescribed surface-layer state.

The caller supplies stability-adjusted wind, friction velocity and scalar
transfer coefficients from a surface-layer scheme. Monin–Obukhov iteration
and roughness/displacement construction are outside this numerical slice.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class AerodynamicParameters(NamedTuple):
    cv: jax.Array
    soil_drag_coefficient: jax.Array
    soil_drag_exponent: jax.Array
    dense_soil_drag: jax.Array
    kinematic_viscosity: jax.Array = 1.5e-5
    karman: jax.Array = .4
    gravity: jax.Array = 9.80616
    stable_soil_factor: jax.Array = .5


class CanopyTransfer(NamedTuple):
    boundary_resistance: jax.Array  # s/m, shared by heat and water at leaves
    heat_above: jax.Array  # s/m
    vapor_above: jax.Array
    heat_below: jax.Array
    vapor_below: jax.Array
    leaf_air_speed: jax.Array  # m/s, source uaf (equals ustar for positive wind)
    valid: jax.Array


def canopy_transfer(effective_wind, friction_velocity, heat_coefficient,
                    vapor_coefficient, leaf_width, exposed_lai, exposed_sai,
                    canopy_height, ground_roughness, canopy_air_temperature,
                    ground_temperature, params: AerodynamicParameters, *,
                    undercanopy_stability=False) -> CanopyTransfer:
    """Port non-biomass-storage boundary/ground resistance expressions.

    Wind/ustar are m/s, leaf width/height/roughness m, temperatures K and
    scalar transfer coefficients dimensionless (source temp1/temp2). Model
    parameters are explicit, not inferred from the unavailable run namelist.
    Arrays broadcast over patches/members. Positive wind and ustar are required.
    The optional stable-soil correction follows Sakaguchi–Zeng in the host.
    """
    ram = effective_wind / friction_velocity**2
    speed = effective_wind*jnp.sqrt(1./(ram*effective_wind))
    cf = params.cv/(jnp.sqrt(speed)*jnp.sqrt(leaf_width))
    rb = 1./(cf*speed)
    above_h = 1./(heat_coefficient*friction_velocity)
    above_q = 1./(vapor_coefficient*friction_velocity)
    sparse = params.karman/(params.soil_drag_coefficient*(ground_roughness*speed/params.kinematic_viscosity)**params.soil_drag_exponent)
    richardson = params.gravity*canopy_height*(canopy_air_temperature-ground_temperature)/(canopy_air_temperature*speed**2)
    dense = params.dense_soil_drag
    if undercanopy_stability:
        dense = jnp.where(canopy_air_temperature>ground_temperature,
                          dense/(1.+params.stable_soil_factor*jnp.minimum(richardson,10.)),dense)
    weight = jnp.exp(-(exposed_lai+exposed_sai))
    ground_drag = sparse*weight+dense*(1.-weight)
    below = 1./(ground_drag*speed)
    valid = jnp.array(True)
    for x in (effective_wind,friction_velocity,heat_coefficient,vapor_coefficient,
              leaf_width,ground_roughness,canopy_air_temperature,ground_temperature,
              params.cv,params.soil_drag_coefficient,params.kinematic_viscosity,
              params.karman,params.gravity,params.dense_soil_drag):
        valid &= jnp.isfinite(x)&(x>0.)
    valid &= (jnp.isfinite(exposed_lai)&(exposed_lai>=0.)&jnp.isfinite(exposed_sai)&(exposed_sai>=0.)
              &jnp.isfinite(canopy_height)&(canopy_height>=0.)
              &jnp.isfinite(params.soil_drag_exponent)&(params.soil_drag_exponent>=0.)
              &jnp.isfinite(params.stable_soil_factor)&(params.stable_soil_factor>=0.))
    for x in (rb,above_h,above_q,below):
        valid &= jnp.isfinite(x)&(x>0.)
    return CanopyTransfer(rb,above_h,above_q,below,below,speed,valid)


def litter_resistance(leaf_air_speed, snow_depth, litter_lai, litter_thickness):
    """Host dry-litter vapor resistance (s/m), before soil-beta/dew switches."""
    exposed = litter_lai*(1.-jnp.minimum(snow_depth/litter_thickness,1.))
    return (1.-jnp.exp(-exposed))/(.004*leaf_air_speed)
