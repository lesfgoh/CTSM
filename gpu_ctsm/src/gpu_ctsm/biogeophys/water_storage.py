"""Selected nonurban/nonlake source endwb and lnd2atm TWS diagnostic."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SoilColumnWaterStores(NamedTuple):
    canopy_liquid: jax.Array  # already patch-to-column averaged, kg/m2
    canopy_snow: jax.Array
    plant_water: jax.Array  # internal FATES water; explicit zero only when disabled
    unresolved_snow: jax.Array  # source h2osno_no_layers, counted as ice
    snow_liquid: jax.Array  # trailing source snow capacity, kg/m2
    snow_ice: jax.Array
    snow_active: jax.Array
    aquifer: jax.Array  # absolute source wa, not net storage above baseline
    aquifer_baseline: jax.Array
    hydrologically_active: jax.Array
    surface_water: jax.Array
    soil_liquid: jax.Array  # ALL thermal ground layers, not only nlevsoi
    soil_ice: jax.Array
    excess_ice: jax.Array


class ColumnWaterStorage(NamedTuple):
    liquid: jax.Array  # kg/m2, may be signed after aquifer baseline subtraction
    ice: jax.Array
    total: jax.Array
    valid: jax.Array


def _serial_sum(x):
    x=jnp.asarray(x)
    return jax.lax.scan(lambda carry,value:(carry+value,None),jnp.zeros(x.shape[:-1],x.dtype),jnp.moveaxis(x,-1,0))[0]


def soil_column_water_storage(stores):
    """ComputeWaterMassNonLake soil/crop branch, subtract_dynbal_baselines=False.

    The aquifer reference baseline is ALWAYS removed for active hydrology,
    even though dynamic-landunit baselines are NOT removed from endwb. Raw
    water-cycle conservation totals have a different purpose and stay intact.
    """
    f=stores
    if jnp.ndim(f.soil_liquid)<1 or jnp.shape(f.soil_liquid)!=jnp.shape(f.soil_ice) or jnp.shape(f.soil_liquid)!=jnp.shape(f.excess_ice):
        raise ValueError('all-ground-layer liquid/ice/excess-ice mapping required')
    if jnp.ndim(f.snow_liquid)<1 or jnp.shape(f.snow_liquid)!=jnp.shape(f.snow_ice) or jnp.shape(f.snow_liquid)!=jnp.shape(f.snow_active):
        raise ValueError('explicit snow capacity and active mask required')
    liquid=jnp.asarray(f.canopy_liquid)+jnp.asarray(f.plant_water)
    ice=jnp.asarray(f.canopy_snow)+jnp.asarray(f.unresolved_snow)
    # Add each source snow layer serially before aquifer and surface water.
    def snow_step(carry,x):
        l,i=carry;liq,ice_value,active=x
        return (l+jnp.where(active,liq,0.),i+jnp.where(active,ice_value,0.)),None
    (liquid,ice),_=jax.lax.scan(snow_step,(liquid,ice),tuple(jnp.moveaxis(jnp.asarray(x),-1,0) for x in (f.snow_liquid,f.snow_ice,f.snow_active)))
    liquid=liquid+jnp.where(f.hydrologically_active,jnp.asarray(f.aquifer)-jnp.asarray(f.aquifer_baseline),0.)
    liquid=liquid+jnp.asarray(f.surface_water)
    def soil_step(carry,x):
        l,i=carry;liq,ice_value,excess=x
        return (l+liq,i+ice_value+excess),None
    (liquid,ice),_=jax.lax.scan(soil_step,(liquid,ice),tuple(jnp.moveaxis(jnp.asarray(x),-1,0) for x in (f.soil_liquid,f.soil_ice,f.excess_ice)))
    valid=jnp.isfinite(liquid)&jnp.isfinite(ice)
    for x in (f.canopy_liquid,f.canopy_snow,f.plant_water,f.unresolved_snow,f.surface_water):valid=valid&jnp.isfinite(x)&(jnp.asarray(x)>=0.)
    for x in (f.soil_liquid,f.soil_ice,f.excess_ice):valid=valid&jnp.all(jnp.isfinite(x)&(jnp.asarray(x)>=0.),axis=-1)
    for x in (f.snow_liquid,f.snow_ice):valid=valid&jnp.all(jnp.where(f.snow_active,jnp.isfinite(x)&(jnp.asarray(x)>=0.),True),axis=-1)
    valid=valid&jnp.where(f.hydrologically_active,jnp.isfinite(f.aquifer)&(jnp.asarray(f.aquifer)>=0.)
        &jnp.isfinite(f.aquifer_baseline)&(jnp.asarray(f.aquifer_baseline)>=0.),True)
    return ColumnWaterStorage(liquid,ice,liquid+ice,valid)


class GridWaterStorage(NamedTuple):
    total: jax.Array  # kg/m2 == mm water
    land: jax.Array
    river: jax.Array
    valid: jax.Array


def gridcell_water_storage(column_mass,column_weights,river_volume,grid_area_km2):
    """lnd2atm TWS = c2g(endwb) + volr[m3]/area[km2]*1e-3.

    Weights are explicit complete effective source c2g gridcell weights. No
    partial-column renormalization and no substitution of soil liquid alone.
    """
    mass=jnp.asarray(column_mass);weights=jnp.asarray(column_weights)
    if mass.ndim<1 or mass.shape!=weights.shape:raise ValueError('complete column mass/area weights required')
    land=_serial_sum(mass*weights);river=jnp.asarray(river_volume)/jnp.asarray(grid_area_km2)*1e-3
    valid=jnp.all(jnp.isfinite(mass)&jnp.isfinite(weights)&(weights>=0.),axis=-1)&(jnp.abs(jnp.sum(weights,axis=-1)-1.)<1e-12)
    valid=valid&jnp.isfinite(river_volume)&(jnp.asarray(river_volume)>=0.)&jnp.isfinite(grid_area_km2)&(jnp.asarray(grid_area_km2)>0.)
    valid=valid&jnp.isfinite(land+river)
    return GridWaterStorage(land+river,land,river,valid)
