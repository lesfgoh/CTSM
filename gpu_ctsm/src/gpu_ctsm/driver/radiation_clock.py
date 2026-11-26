"""CTSM end-of-record normalized radiation scheduling, selected Norman path."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..radiation.norman import norman_radiation
from ..state.radiation import RadiationClock
from ..biogeophys.ground_albedo import cold_ground_albedo
from ..radiation.snow_radiation import cold_snow_radiation


class RadiationClockUpdate(NamedTuple):
    state: RadiationClock
    updated: jax.Array
    valid: jax.Array  # caller must commit the complete host record atomically


class ClockedInterval(NamedTuple):
    interval: object  # EvolvingIntervalOutput; invalid prefix is never committed
    clock: RadiationClock
    committed: jax.Array


class AlbedoSchedule(NamedTuple):
    doalb: jax.Array
    valid: jax.Array


def albedo_schedule(nstep,nextsw_cday,caldayp1,*,coupler='nuopc'):
    """Pinned coupler doalb rule, with explicit calendar/atmosphere inputs.

    nstep is one based. NUOPC compares the atmosphere's next solar day to
    the next land calendar day on its first step; LILAC forces false there.
    Both use the >= -0.5 solar-day sentinel rule afterward. Orbital/calendar
    generation remains the caller's responsibility.
    """
    if coupler not in ('nuopc','lilac'):raise ValueError('coupler must be nuopc or lilac')
    nstep=jnp.asarray(nstep)
    if not jnp.issubdtype(nstep.dtype,jnp.integer):raise ValueError('nstep must be integer')
    first=(jnp.abs(nextsw_cday-caldayp1)<1e-10) if coupler=='nuopc' else jnp.asarray(False)
    due=jnp.where(nstep==1,first,jnp.asarray(nextsw_cday)>=-.5)
    valid=(nstep>=1)&jnp.isfinite(nextsw_cday)&jnp.isfinite(caldayp1)
    return AlbedoSchedule(due&valid,valid)


def cold_radiation_clock(template,*,ground=None,snow_capacity=None):
    """SurfaceAlbedoType cold defaults plus zero FATES layer diagnostics.

    This initializes optical memory only, not land/vegetation stores. HLM
    patch/ground albedos start at .2, canopy absorption zero, transmission one.
    FATES normalized night defaults instead use perfect reflection; those are
    installed by the first scheduled solve if its look-ahead zenith is night.
    """
    if snow_capacity is not None and ground is None:
        raise ValueError('SNICAR clock requires ground optics')
    geometry=template._replace(coszen=jnp.zeros_like(template.coszen),
        canopy_snow=jnp.zeros_like(template.canopy_snow),
        ground_albedo_direct=jnp.full_like(template.ground_albedo_direct,.2),
        ground_albedo_diffuse=jnp.full_like(template.ground_albedo_diffuse,.2))
    response=norman_radiation(geometry)
    response=response._replace(albedo=jnp.full_like(response.albedo,.2),
        ground_absorption=jnp.full_like(response.ground_absorption,.8),
        ground_direct=jnp.broadcast_to(
            jnp.array([[1.,1.],[0.,0.]],dtype=response.ground_direct.dtype),
            response.ground_direct.shape),
        ground_diffuse=jnp.broadcast_to(
            jnp.array([[0.,0.],[1.,1.]],dtype=response.ground_diffuse.dtype),
            response.ground_diffuse.shape))
    return RadiationClock(geometry,response,jnp.asarray(0,jnp.int32),jnp.asarray(0,jnp.int32),
        jnp.asarray(True),jnp.asarray(True),
        None if ground is None else cold_ground_albedo(subgrid_fluxes=ground.subgrid_fluxes),
        None if snow_capacity is None else cold_snow_radiation(snow_capacity,dtype=response.albedo.dtype),
        jnp.asarray(False))


def update_radiation_clock(clock,candidate,doalb,*,completed=True,candidate_valid=True,validity_policy='strict',
                           ground=None,snow=None):
    """Prepare the NEXT record's response after a completed current record.

    candidate contains current source geometry, pre-energy canopy snow
    diagnostic, next zenith and chosen ground albedo. doalb is the explicit
    host scheduling flag. A cold run forces its first end-of-record solve
    even if doalb=False, matching clm_driver's Norman cold-start branch.
    Failed/exhausted intervals and invalid optical proposals leave ALL clock
    memory unchanged. Call once per host record, outside adaptive trials.
    A site can carry a batch of normalized patch responses under one host
    clock. Every patch must pass validation for the site to advance.
    """
    for flag in (completed,doalb,clock.step):
        if jnp.ndim(flag)!=0:raise ValueError('host radiation clock flags must be scalar')
    if jax.tree.structure(candidate)!=jax.tree.structure(clock.geometry):
        raise ValueError('candidate must retain the normalized geometry structure')
    if any(jnp.shape(a)!=jnp.shape(b) for a,b in zip(candidate,clock.geometry)):
        raise ValueError('radiation clock capacities/shapes must remain fixed')
    doalb=jnp.asarray(doalb,bool)
    first_cold=clock.cold_start&(clock.step==0)
    due=doalb|first_cold
    # The first cold special branch calls FATES directly without SurfaceAlbedo;
    # ground albedos remain the previously initialized HLM values.
    keep_ground=first_cold&~doalb
    effective=candidate._replace(
        ground_albedo_direct=jnp.where(keep_ground,clock.geometry.ground_albedo_direct,candidate.ground_albedo_direct),
        ground_albedo_diffuse=jnp.where(keep_ground,clock.geometry.ground_albedo_diffuse,candidate.ground_albedo_diffuse))
    if validity_policy not in ('strict','source'):raise ValueError('validity_policy must be strict or source')
    response=jax.lax.cond(jnp.asarray(completed,bool)&due,lambda x:norman_radiation(x,validity_policy=validity_policy),
        lambda _:clock.response,effective)
    quality_ok=jnp.all(response.physical_valid) if validity_policy=='strict' else jnp.asarray(True)
    valid=(jnp.asarray(completed,bool)&jnp.all(response.valid)&quality_ok
           &(~due|jnp.all(jnp.asarray(candidate_valid,bool))))
    if clock.ground is None:
        if ground is not None:raise ValueError('initialize the clock with ground optics before adding optical state')
        new_ground=None
    else:
        ground=clock.ground if ground is None else ground
        if jax.tree.structure(ground)!=jax.tree.structure(clock.ground):
            raise ValueError('ground optical state must retain its PyTree structure')
        if any(jnp.shape(a)!=jnp.shape(b) for a,b in zip(ground,clock.ground)):
            raise ValueError('ground optical state shapes must remain fixed')
        matches=(jnp.all(jnp.abs(ground.direct-candidate.ground_albedo_direct)<1e-12)
            &jnp.all(jnp.abs(ground.diffuse-candidate.ground_albedo_diffuse)<1e-12))
        valid &= jnp.where(due&doalb,ground.valid&matches,clock.ground.valid)
    if clock.snow is None:
        if snow is not None:raise ValueError('initialize the clock with snow capacity before adding SNICAR state')
        new_snow=None
    else:
        snow=clock.snow if snow is None else snow
        if jax.tree.structure(snow)!=jax.tree.structure(clock.snow) or any(
                jnp.shape(a)!=jnp.shape(b) for a,b in zip(jax.tree.leaves(snow),jax.tree.leaves(clock.snow))):
            raise ValueError('snow optical state capacities/shapes must remain fixed')
        if ground is None:raise ValueError('SNICAR clock requires matching ground optics')
        snow_matches=jnp.all(jnp.where(ground.snow_fraction>0,
            jnp.abs(snow.albedo-jnp.stack((ground.snow_direct,ground.snow_diffuse)))<1e-12,True))
        quality=snow.physical_valid if validity_policy=='strict' else jnp.asarray(True)
        held_quality=clock.snow.physical_valid if validity_policy=='strict' else jnp.asarray(True)
        valid &= jnp.where(doalb,snow.valid&quality&snow_matches,
            clock.snow.valid&(~jnp.asarray(clock.snow_initialized)|held_quality))
        new_snow=jax.tree.map(lambda new,old:jnp.where(valid&doalb,new,old),snow,clock.snow)
    # Select all optical stores only after every validation, so a failed
    # SNICAR proposal cannot partially install the ground/canopy snapshot.
    if clock.ground is not None:
        new_ground=jax.tree.map(lambda new,old:jnp.where(valid&doalb,new,old),ground,clock.ground)
    changed=valid&due
    geometry=jax.tree.map(lambda new,old:jnp.where(changed,new,old),effective,clock.geometry)
    response=jax.tree.map(lambda new,old:jnp.where(changed,new,old),response,clock.response)
    state=RadiationClock(geometry,response,clock.step+valid.astype(jnp.int32),
        clock.updates+changed.astype(jnp.int32),clock.cold_start,clock.initial_defaults&~changed,new_ground,new_snow,
        jnp.asarray(clock.snow_initialized)|(valid&doalb&(clock.snow is not None)))
    return RadiationClockUpdate(state,changed,valid)


def commit_clocked_interval(interval,initial_state,clock,candidate,doalb,*,
        candidate_valid=True,validity_policy='strict',ground=None,snow=None):
    """Atomically commit a complete land interval and its next optical state.

    Candidate geometry must use the accepted pre-energy interception
    diagnostic and next-record solar/ground-optical inputs. A failed land
    interval or invalid scheduled optical update restores both states; the
    interval's diagnostic flux totals still describe the attempted prefix and
    must only be used when committed=True. Adaptive trials never call this.
    """
    if jax.tree.structure(interval.state)!=jax.tree.structure(initial_state):
        raise ValueError('initial and proposed land states must have the same PyTree structure')
    update=update_radiation_clock(clock,candidate,doalb,completed=interval.valid&interval.completed,
        candidate_valid=candidate_valid,validity_policy=validity_policy,ground=ground,snow=snow)
    committed=interval.valid&update.valid
    state=jax.tree.map(lambda new,old:jnp.where(committed,new,old),interval.state,initial_state)
    result=interval._replace(state=state,valid=committed,completed=interval.completed&committed)
    return ClockedInterval(result,update.state,committed)
