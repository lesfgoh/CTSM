"""Map physical column endpoints to complete source water diagnostics."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SnowLayers
from ..biogeophys.phase_change import decode_enthalpy
from ..biogeophys.water_storage import SoilColumnWaterStores,soil_column_water_storage


class WaterStorageBoundary(NamedTuple):
    stores: SoilColumnWaterStores
    valid: jax.Array


def physical_water_storage(state,*,plant_water,excess_ice,aquifer_baseline,
                           hydrologically_active,unresolved_snow):
    """Map columns (including a leading column axis), without invented stores.

    Bulk snow is one resolved slot unless explicitly marked unresolved.
    Unresolved snow contributes its full mass to the source no-layer store;
    resolved liquid/ice are decoded from the physical enthalpy convention.
    This is an endpoint adapter, not a pre-drainage reaction-state producer.
    """
    liquid=jnp.asarray(state.soil.liquid);ice=jnp.asarray(state.soil.ice)
    if liquid.ndim!=2 or ice.shape!=liquid.shape:
        raise ValueError('explicit column/all-ground axes required')
    columns=liquid.shape[:-1]
    extras=(plant_water,aquifer_baseline,hydrologically_active,unresolved_snow)
    if any(jnp.shape(x)!=columns for x in extras) or jnp.shape(excess_ice)!=liquid.shape:
        raise ValueError('complete per-column held stores and all-ground excess ice required')
    if any(jnp.shape(x)!=columns for x in (state.canopy.liquid,state.canopy.snow,state.surface.water,state.aquifer.water)):
        raise ValueError('physical surface/canopy/aquifer column axes required')
    snow=state.snow
    if isinstance(snow,SnowLayers):
        mass=jnp.asarray(snow.water);energy=jnp.asarray(snow.enthalpy)
    else:
        mass=jnp.asarray(snow.water)[...,None];energy=jnp.asarray(snow.enthalpy)[...,None]
    if mass.ndim!=2 or mass.shape[:-1]!=columns or energy.shape!=mass.shape:
        raise ValueError('snow columns/capacity must match ground columns')
    phase=decode_enthalpy(mass,energy)
    unresolved=jnp.asarray(unresolved_snow,dtype=bool)
    active=(mass>0.)&~unresolved[...,None]
    stores=SoilColumnWaterStores(state.canopy.liquid,state.canopy.snow,plant_water,
        jnp.where(unresolved,jnp.sum(mass,axis=-1),0.),
        jnp.where(active,phase.liquid,0.),jnp.where(active,phase.ice,0.),active,
        state.aquifer.water,aquifer_baseline,hydrologically_active,state.surface.water,
        liquid,ice,excess_ice)
    storage=soil_column_water_storage(stores)
    valid=storage.valid&jnp.all(phase.valid&jnp.isfinite(mass)&(mass>=0.)&jnp.isfinite(energy),axis=-1)
    return WaterStorageBoundary(stores,valid)
