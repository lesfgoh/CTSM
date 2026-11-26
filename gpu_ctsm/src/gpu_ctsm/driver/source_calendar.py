"""Pinned CTSM daily-dynamics gate; calendar ownership remains in the host."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SourceDailyGate(NamedTuple):
    due: jax.Array
    valid: jax.Array


def source_daily_dynamics_gate(current_time_of_day,land_timestep):
    """clm_time_manager:is_beg_curr_day uses TOD == dtime, not TOD == 0.

    TOD is get_curr_date's CURRENT step-end timestamp, in integer seconds.
    clm_driver calls FATES dynamics after soil drainage, before CH4, and
    has already accumulated current canopy leaf/carbon fluxes before dynamics.
    This predicate does not
    itself publish holds, reset buffers or infer a date from recycled forcing.
    """
    tod,dt=jnp.broadcast_arrays(jnp.asarray(current_time_of_day),jnp.asarray(land_timestep))
    valid=(jnp.isfinite(tod)&(tod>=0.)&(tod<86400.)&(tod==jnp.floor(tod))
        &jnp.isfinite(dt)&(dt>0.)&(dt<=86400.)&(dt==jnp.floor(dt)))
    return SourceDailyGate(valid&(tod==dt),valid)
