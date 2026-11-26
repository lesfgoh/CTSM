"""Selected gas checkpoint: both zones, annual history and lagged O2 fields."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.methane_history import MethaneAnnualHistory
from ..biogeochem.methane_inundation import MethaneInundationMemory
from ..biogeochem.methane_surface import SurfaceGasState
from .methane_zone import MethaneZoneState
from .methane_column import MethaneColumnState,methane_column_step


class MethaneOxygenDiagnostics(NamedTuple):
    unsaturated_demand: jax.Array  # mol/m3/s actual o2_decomp_depth after competition
    saturated_demand: jax.Array
    unsaturated_stress: jax.Array
    saturated_stress: jax.Array


class MethaneCheckpoint(NamedTuple):
    column: MethaneColumnState
    annual: MethaneAnnualHistory
    oxygen: MethaneOxygenDiagnostics


class MethaneCheckpointStep(NamedTuple):
    checkpoint: MethaneCheckpoint
    column: object  # proposals; only accumulate receipts on final commit
    committed: jax.Array


def cold_methane_checkpoint(physical_layers,*,dtype=jnp.float64):
    """Native soil/crop InitCold values for represented active gas fields.

    Physical_layers is nlevsoi, not total thermal soil/bedrock capacity.
    Missing annual means are represented by initialized=False and zero
    payload; no source sentinel enters numerical arithmetic. FATES plant,
    physical soil, carbon/nitrogen cold stocks and parameter mapping are
    separate required producers, not supplied by this constructor.
    """
    if not isinstance(physical_layers,int) or physical_layers<1:raise ValueError('positive static physical soil capacity required')
    zero=jnp.zeros(physical_layers,dtype=dtype);one=jnp.ones_like(zero);scalar=jnp.array(0.,dtype=dtype)
    dry=MethaneZoneState(zero,zero,SurfaceGasState(scalar,scalar,jnp.array(.05,dtype=dtype)),one)
    wet=MethaneZoneState(zero,zero,SurfaceGasState(scalar,scalar,jnp.array(.01,dtype=dtype)),one)
    column=MethaneColumnState(dry,wet,MethaneInundationMemory(scalar,scalar,scalar,scalar,jnp.array(True)))
    annual=MethaneAnnualHistory(scalar,scalar,scalar,scalar,scalar,jnp.array(False))
    return MethaneCheckpoint(column,annual,MethaneOxygenDiagnostics(zero,zero,one,one))


def methane_checkpoint_step(checkpoint,forcing,parameters,water_table_layer,timestep,diagnosed_fraction,
        snow_depth,runoff,latitude,runoff_timescale,high_latitude_factor,surface_redox_timescale,
        *,days_per_year=365.,**configuration):
    """Annual update occurs after new inundation, before production/zones.

    Complete selected gas stage only: outer physical/soil/vegetation/clock
    state must still select the same accepted record. Source gridcell first
    flags need outer multi-column synchronization. Call once per gas record.
    """
    out=methane_column_step(checkpoint.column,forcing,parameters,water_table_layer,timestep,diagnosed_fraction,
        snow_depth,runoff,latitude,runoff_timescale,high_latitude_factor,surface_redox_timescale,
        annual_history=checkpoint.annual,days_per_year=days_per_year,**configuration)
    dry=out.unsaturated.competition;wet=out.saturated.competition
    candidate=MethaneCheckpoint(out.state,out.annual_update.history,MethaneOxygenDiagnostics(
        dry.realized.oxygen_decomposition,wet.realized.oxygen_decomposition,dry.oxygen_stress,wet.oxygen_stress))
    valid=out.committed
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,checkpoint)
    return MethaneCheckpointStep(selected,out,valid)
