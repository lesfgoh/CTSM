"""Source inundation memory and CH4-only area remapping before gas zones."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class MethaneInundationMemory(NamedTuple):
    fraction: jax.Array
    pre_snow: jax.Array
    lagged_fraction: jax.Array
    lagged_runoff: jax.Array
    first_step: jax.Array  # source gridcell flag; outer grid driver owns synchronization


class InundationUpdate(NamedTuple):
    memory: MethaneInundationMemory
    valid: jax.Array


def advance_methane_inundation(memory,diagnosed_fraction,snow_depth,runoff,latitude,timestep,
        runoff_timescale,high_latitude_factor,redox_timescale):
    """Source order; timescales seconds. Diagnosis/stream producer is external.

    Latitude comparison is latitude<45, NOT absolute latitude. Snow retains
    last snow-free inundation. This proposal does not clear first_step; clear
    it only after the complete gas/grid record succeeds.
    """
    dt=jnp.asarray(timestep);tau=jnp.asarray(runoff_timescale)*jnp.where(jnp.asarray(latitude)<45.,1.,high_latitude_factor)
    decay=jnp.exp(-dt/tau)
    lagged_runoff=memory.lagged_runoff*decay+runoff*(1.-decay)
    fraction=jnp.where(jnp.asarray(snow_depth)<=0.,jnp.clip(diagnosed_fraction,0.,1.),memory.pre_snow)
    pre_snow=jnp.where(jnp.asarray(snow_depth)<=0.,fraction,memory.pre_snow)
    redox_decay=jnp.exp(-dt/jnp.where(jnp.asarray(redox_timescale)>0.,redox_timescale,1.))
    lagged=jnp.where(jnp.asarray(redox_timescale)>0.,memory.lagged_fraction*redox_decay+fraction*(1.-redox_decay),fraction)
    new=MethaneInundationMemory(fraction,pre_snow,lagged,lagged_runoff,memory.first_step)
    valid=jnp.isfinite(dt)&(dt>0.)&jnp.isfinite(tau)&(tau>0.)&jnp.isfinite(high_latitude_factor)&(jnp.asarray(high_latitude_factor)>0.)
    valid=valid&jnp.isfinite(latitude)&(jnp.abs(jnp.asarray(latitude))<=90.)&jnp.isfinite(snow_depth)&jnp.isfinite(runoff)&jnp.isfinite(diagnosed_fraction)
    valid=valid&jnp.isfinite(redox_timescale)&(jnp.asarray(redox_timescale)>=0.)&jnp.isfinite(memory.lagged_runoff)&jnp.isfinite(lagged_runoff)
    for value in (memory.fraction,memory.pre_snow,memory.lagged_fraction,fraction,lagged):
        valid=valid&jnp.isfinite(value)&(value>=0.)&(value<=1.)
    return InundationUpdate(new,valid)


class InundationMixing(NamedTuple):
    unsaturated: object
    saturated: object
    methane_change: jax.Array  # mol/m2; nonzero first-step remap retained explicitly
    oxygen_change: jax.Array  # source does NOT mix O2, so area changes can change inventory
    valid: jax.Array


def zone_inventory(zone,thickness):
    return jnp.array([jnp.sum(zone.methane*thickness)+zone.surface.methane*zone.surface.thickness,
        jnp.sum(zone.oxygen*thickness)+zone.surface.oxygen*zone.surface.thickness])


def mix_methane_inundation(unsaturated,saturated,previous_fraction,fraction,first_step,thickness):
    """Native resolved + unequal-thickness virtual CH4 remap; leave O2 alone."""
    dz=jnp.asarray(thickness);old=jnp.asarray(previous_fraction);new=jnp.asarray(fraction);delta=new-old
    rising=(delta>0.)&~jnp.asarray(first_step);falling=(delta<0.)&~jnp.asarray(first_step)
    safe_new=jnp.where(new>0.,new,1.);safe_dry=jnp.where(new<1.,1.-new,1.)
    wet_c=jnp.where(rising,(old*saturated.methane+delta*unsaturated.methane)/safe_new,saturated.methane)
    dry_c=jnp.where(falling,((1.-old)*unsaturated.methane-delta*saturated.methane)/safe_dry,unsaturated.methane)
    wet_surface=jnp.where(rising,(old*saturated.surface.methane+delta*unsaturated.surface.methane
        *(unsaturated.surface.thickness/saturated.surface.thickness))/safe_new,saturated.surface.methane)
    dry_surface=jnp.where(falling,((1.-old)*unsaturated.surface.methane-delta*saturated.surface.methane
        *(saturated.surface.thickness/unsaturated.surface.thickness))/safe_dry,unsaturated.surface.methane)
    wet=saturated._replace(methane=wet_c,surface=saturated.surface._replace(methane=wet_surface))
    dry=unsaturated._replace(methane=dry_c,surface=unsaturated.surface._replace(methane=dry_surface))
    before=(1.-old)*zone_inventory(unsaturated,dz)+old*zone_inventory(saturated,dz)
    after=(1.-new)*zone_inventory(dry,dz)+new*zone_inventory(wet,dz)
    change=after-before
    valid=jnp.isfinite(old)&(old>=0.)&(old<=1.)&jnp.isfinite(new)&(new>=0.)&(new<=1.)
    valid=valid&jnp.all(jnp.isfinite(dz)&(dz>0.))&jnp.all(jnp.isfinite(change))
    for z in (unsaturated,saturated):
        valid=valid&jnp.all(jnp.isfinite(z.methane)&(z.methane>=0.)&jnp.isfinite(z.oxygen)&(z.oxygen>=0.))
        valid=valid&jnp.isfinite(z.surface.thickness)&(z.surface.thickness>0.)&jnp.isfinite(z.surface.methane)&(z.surface.methane>=0.)
        valid=valid&jnp.isfinite(z.surface.oxygen)&(z.surface.oxygen>=0.)
    valid=valid&(jnp.asarray(first_step)|(jnp.abs(change[0])<1e-9))
    return InundationMixing(dry,wet,change[0],change[1],valid)
