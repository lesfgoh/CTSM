"""Atomic source records and explicit-bound monthly history for replay scans."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .monthly import accumulate_monthly


class ReplayCheckpoint(NamedTuple):
    model: object  # complete SourceRecordCheckpoint, including spin-up-dependent state
    monthly: object  # MonthlyLedger on explicit model-calendar bounds, or None during spinup
    records: jax.Array


class ReplayRecord(NamedTuple):
    payload: object  # forcing/solar/source TOD and date, owned by the configured host
    start: jax.Array  # monotone model seconds; never reset at forcing recycling
    stop: jax.Array


class ReplayStep(NamedTuple):
    checkpoint: ReplayCheckpoint
    source: object  # uncommitted unless outer committed=True
    monthly: object
    committed: jax.Array


def run_replay_chunks(initial, chunks, advance, *, on_chunk=None):
    """Run bounded forward replay with separately compiled physics and acceptance.

    The callback returns (checkpoint, committed), optionally followed by
    diagnostics. A rejected record leaves
    the last complete checkpoint available to the caller. The chunk callback
    runs only after every record in that chunk commits.
    """
    checkpoint = initial
    for chunk in chunks:
        for index in range(len(chunk.start)):
            record = jax.tree.map(lambda value: value[index], chunk)
            candidate, committed, *_ = advance(checkpoint, record)
            if not bool(committed):
                return checkpoint, False
            checkpoint = candidate
        if on_chunk is not None:
            on_chunk(checkpoint)
    return checkpoint, True


def demographic_gpp_integral(patches, gross, site_area):
    """Map accepted cohort GPP (kg C per individual) to g C per site m².

    Use the pre-record inventory, which produced the fluxes. The post-record
    inventory may have reordered cohorts, recruited seedlings or split patches.
    """
    active = patches.active[:, None] & patches.cohorts.active
    if gross.shape == active.shape[1:] and active.shape[0] == 1:
        gross = gross[None, :]
    if gross.shape != active.shape or jnp.ndim(site_area) != 0:
        raise ValueError('GPP requires accepted totals for each pre-record cohort slot')
    counts = jnp.where(active, patches.cohorts.number, 0.)
    amount = jnp.sum(counts * jnp.where(active, gross, 0.))
    return jnp.where(jnp.isfinite(site_area) & (site_area > 0.),
                     1000. * amount / jnp.where(site_area > 0., site_area, 1.), jnp.nan)


def advance_replay_record(initial,record,advance,history_integrals):
    """Publish physical, vegetation, soil/gas, clock and monthly data together.

    advance(model, payload) must be the configured actual source producer.
    history_integrals(source_step) supplies explicit integrated history fields
    with source units/area/NEE/offline policies already resolved. This wrapper
    does not infer NEE, reconstruct cold pools, or call a schedule a simulation.
    Use trajectory.integrate_records for bounded/rematerialized chunk scans
    and io.checkpoint for accepted cycle/evaluation checkpoints. No derivative
    is detached at these in-memory boundaries.
    """
    out=advance(initial.model,record.payload)
    duration=out.record.interval.elapsed
    coherent=(out.committed&jnp.isfinite(duration)&(duration>0.)
        &(jnp.abs(record.stop-record.start-duration)<1e-8))
    if initial.monthly is None:
        valid = coherent & (jnp.abs(record.start - initial.records * duration) < 1e-8)
        candidate = ReplayCheckpoint(out.checkpoint, None, initial.records + 1)
        selected = jax.tree.map(lambda new, old: jnp.where(valid, new, old), candidate, initial)
        return ReplayStep(selected, out, None, valid)
    monthly=accumulate_monthly(initial.monthly,record.start,record.stop,
        history_integrals(out),accepted=coherent)
    valid=coherent&monthly.valid
    candidate=ReplayCheckpoint(out.checkpoint,monthly.state,initial.records+1)
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,initial)
    return ReplayStep(selected,out,monthly,valid)
