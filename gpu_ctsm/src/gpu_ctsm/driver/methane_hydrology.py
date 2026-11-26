"""Diagnose source hydrologic gas boundaries before the atomic gas checkpoint."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.methane_hydrology import methane_water_table,tws_inundation
from .methane_checkpoint import methane_checkpoint_step


class HydrologicMethaneStep(NamedTuple):
    checkpoint: object
    gas: object
    water_table: object
    inundation: object
    committed: jax.Array


def methane_from_hydrology(checkpoint,forcing,parameters,total_water_storage,tws_slope,tws_intercept,
        saturation_threshold,timestep,snow_depth,runoff,latitude,runoff_timescale,high_latitude_factor,
        surface_redox_timescale,**configuration):
    """Pinned TWS path; total_water_storage must be source gridcell kg/m2.

    Host-only I/O maps the stream coefficients with native ESMF weights.
    This routine does not replace total storage by soil liquid or groundwater
    alone. Full physical TWS producer and accepted land record remain required.
    """
    soil=forcing.soil
    table=methane_water_table(soil.temperature,soil.water_volume,soil.porosity,saturation_threshold)
    inundation=tws_inundation(total_water_storage,tws_slope,tws_intercept)
    out=methane_checkpoint_step(checkpoint,forcing,parameters,table.layer,timestep,inundation.fraction,
        snow_depth,runoff,latitude,runoff_timescale,high_latitude_factor,surface_redox_timescale,**configuration)
    valid=table.valid&inundation.valid&out.committed
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),out.checkpoint,checkpoint)
    return HydrologicMethaneStep(selected,out,table,inundation,valid)
