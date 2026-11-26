"""Accepted-record lag of lnd2atm TWS into methane's earlier driver call."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeophys.water_storage import soil_column_water_storage,gridcell_water_storage
from .methane_hydrology import methane_from_hydrology
from .methane_checkpoint import cold_methane_checkpoint


class LaggedWaterStorage(NamedTuple):
    value: jax.Array  # source tws_grc; cold InitHistory spval=1e36
    initialized: jax.Array


class WaterCoupledMethaneCheckpoint(NamedTuple):
    gas: object
    storage: LaggedWaterStorage


def cold_water_coupled_methane_checkpoint(physical_layers,*,dtype=jnp.float64):
    """Cold active gas state plus source InitHistory missing-TWS sentinel.

    lnd2atm_minimal during initialization does not set TWS. Retain the
    source sentinel until the first complete lnd2atm refresh, rather than
    substituting a newly computed inventory before methane's first call.
    """
    return WaterCoupledMethaneCheckpoint(cold_methane_checkpoint(physical_layers,dtype=dtype),
        LaggedWaterStorage(jnp.array(1e36,dtype=dtype),jnp.array(False)))


class WaterCoupledMethaneStep(NamedTuple):
    checkpoint: WaterCoupledMethaneCheckpoint
    gas: object
    columns: object
    storage: object  # current post-drainage/lnd2atm diagnostic, for NEXT gas record
    committed: jax.Array


def methane_with_water_storage(checkpoint,forcing,parameters,stores,column_weights,river_volume,grid_area_km2,
        gas_column,saturation_threshold,tws_slope,tws_intercept,timestep,snow_depth,runoff,latitude,
        runoff_timescale,high_latitude_factor,surface_redox_timescale,**configuration):
    """Selected soil-column gas record with explicit complete grid storage.

    stores has leading column and trailing ground/snow axes; effective c2g
    weights cover the whole represented gridcell. Source HydrologyDrainage
    produces endwb before ch4, but lnd2atm refreshes tws AFTER ch4. Thus this
    call consumes prior storage and only commits current TWS for next call.
    Physical land state is input here; outer land/soil/clock commit remains
    required. No inferred aquifer baseline, plant water or river volume.
    """
    columns=soil_column_water_storage(stores)
    storage=gridcell_water_storage(columns.total,column_weights,river_volume,grid_area_km2)
    out=methane_from_hydrology(checkpoint.gas,forcing,parameters,checkpoint.storage.value,tws_slope,tws_intercept,
        saturation_threshold,timestep,snow_depth,runoff,latitude,runoff_timescale,high_latitude_factor,
        surface_redox_timescale,**configuration)
    n=forcing.soil.liquid.size
    if jnp.ndim(stores.soil_liquid)!=2 or stores.soil_liquid.shape[-1]<n:
        raise ValueError('complete grid column by all-ground-layer storage mapping required')
    index=jnp.asarray(gas_column);safe=jnp.clip(index,0,stores.soil_liquid.shape[0]-1).astype(jnp.int32)
    geometry=(index==jnp.floor(index))&(index>=0)&(index<stores.soil_liquid.shape[0])
    geometry=geometry&jnp.all(jnp.abs(stores.soil_liquid[safe,:n]-forcing.soil.liquid)<1e-12)
    geometry=geometry&jnp.all(jnp.abs(stores.soil_ice[safe,:n]-forcing.soil.ice)<1e-12)
    valid=out.committed&jnp.all(columns.valid)&storage.valid&geometry&jnp.isfinite(checkpoint.storage.value)
    candidate=WaterCoupledMethaneCheckpoint(out.checkpoint,LaggedWaterStorage(storage.total,jnp.array(True)))
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,checkpoint)
    return WaterCoupledMethaneStep(selected,out,columns,storage,valid)
