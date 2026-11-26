"""Source FATES-column annual methane history; patch NPP stays in FATES."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class MethaneAnnualHistory(NamedTuple):
    elapsed: jax.Array  # seconds, source annsum_counter
    temporary_respiration: jax.Array  # source tempavg_somhr
    temporary_inundation: jax.Array  # SOM-HR-weighted fraction numerator
    respiration: jax.Array
    inundation: jax.Array
    initialized: jax.Array  # explicit replacement for source first-year spval


class MethaneAnnualUpdate(NamedTuple):
    history: MethaneAnnualHistory
    rolled_over: jax.Array
    valid: jax.Array


def methane_annual_update(history,som_respiration,inundation,timestep,days_per_year):
    """Native ch4_annualupdate FATES column path, including skipped sample.

    Increment counter first. At >=year publish PRIOR accumulators, reset all
    three accumulators, and do NOT add this call's sample or carry overshoot.
    Patch NPP means are not updated here for FATES; use its held boundary.
    """
    h=history;dt=jnp.asarray(timestep);year=jnp.asarray(days_per_year)*86400.
    elapsed=h.elapsed+dt;roll=elapsed>=year
    annual=jnp.where(roll,h.temporary_respiration,h.respiration)
    weighted=jnp.where(roll,jnp.where(h.temporary_respiration>0.,h.temporary_inundation/jnp.where(
        h.temporary_respiration>0.,h.temporary_respiration,1.),0.),h.inundation)
    new=MethaneAnnualHistory(jnp.where(roll,0.,elapsed),
        jnp.where(roll,0.,h.temporary_respiration+dt/year*som_respiration),
        jnp.where(roll,0.,h.temporary_inundation+dt/year*inundation*som_respiration),
        annual,weighted,h.initialized|roll)
    valid=jnp.isfinite(dt)&(dt>0.)&jnp.isfinite(year)&(year>0.)&jnp.isfinite(som_respiration)&(som_respiration>=0.)
    valid=valid&jnp.isfinite(inundation)&(inundation>=0.)&(inundation<=1.)
    valid=valid&jnp.isfinite(h.elapsed)&(h.elapsed>=0.)&(h.elapsed<year)
    for x in (h.temporary_respiration,h.temporary_inundation,h.respiration,h.inundation):valid=valid&jnp.isfinite(x)&(x>=0.)
    valid=valid&(h.inundation<=1.)&(h.temporary_inundation<=h.temporary_respiration+1e-12)
    for x in jax.tree.leaves(new):valid=valid&jnp.all(jnp.isfinite(x))
    return MethaneAnnualUpdate(new,roll,valid)
