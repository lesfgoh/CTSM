"""Shared thermal grid with a static hydrologic prefix and dry bedrock below."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .soil_grid import grid_from_interfaces
from .soil_hydraulics import SoilHydraulics


class BedrockParameters(NamedTuple):
    heat_capacity: jax.Array = 2.e6  # J/m3/K, local clm_varcon csol_bedrock
    conductivity: jax.Array = 3.  # W/m/K, local clm_varcon thk_bedrock


def layer_count(grid,hydrologic_layers=None):
    n=grid.centers.shape[0]
    h=n if hydrologic_layers is None else hydrologic_layers
    if not isinstance(h,int) or not 1<=h<=n:
        raise ValueError('hydrologic_layers must be a static integer in [1, thermal layer count]')
    return h


def hydrologic_grid(grid,hydrologic_layers=None):
    h=layer_count(grid,hydrologic_layers)
    return grid_from_interfaces(grid.interfaces[:h+1],grid.centers[:h])


def take_hydrologic(value,grid,hydrologic_layers=None):
    h=layer_count(grid,hydrologic_layers);n=grid.centers.shape[0]
    value=jnp.asarray(value)
    if value.ndim==0:return jnp.broadcast_to(value,(h,))
    if value.shape[-1] not in (h,n):raise ValueError('layer array must match hydrologic or thermal layer count')
    return value[...,:h]


def hydrologic_parameters(params,grid,hydrologic_layers=None):
    return SoilHydraulics(*(take_hydrologic(x,grid,hydrologic_layers) for x in params))


def extend_layers(value,grid,hydrologic_layers=None,fill=0.):
    """Extend a prefix field; callers choose the value in dry thermal layers."""
    h=layer_count(grid,hydrologic_layers);n=grid.centers.shape[0]
    value=jnp.asarray(value)
    prefix=take_hydrologic(value,grid,h)
    return jnp.concatenate((prefix,jnp.full(prefix.shape[:-1]+(n-h,),fill,dtype=prefix.dtype)),axis=-1)


def thermal_field(value,grid,hydrologic_layers=None):
    value=jnp.asarray(value);n=grid.centers.shape[0]
    if value.ndim==0:return jnp.broadcast_to(value,(n,))
    if value.shape[-1]==n:return value
    # Placeholder values in rock are overridden by its own material properties.
    return extend_layers(value,grid,hydrologic_layers,fill=1.)


def rock_mask(grid,hydrologic_layers=None):
    return jnp.arange(grid.centers.shape[0])>=layer_count(grid,hydrologic_layers)
