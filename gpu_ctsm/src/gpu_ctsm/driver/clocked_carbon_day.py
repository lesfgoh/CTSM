"""Atomic accepted-record accumulation before a source-ordered carbon day."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.carbon import DailyCarbonState,CohortCarbonTotals
from ..biogeochem.carbon_balance import accumulate_carbon_totals
from .vegetation_snow_record import VegetationSnowRates,VegetationRecordRates


class DayLedger(NamedTuple):
    elapsed: jax.Array
    water_input: jax.Array  # mm, column area
    water_loss: jax.Array
    energy_input: jax.Array  # J/m2, includes explicit source numerical heat
    energy_output: jax.Array
    optical_shortwave: jax.Array  # J/m2; cached atmospheric optical journal
    thermal_shortwave: jax.Array  # J/m2; actual current-area ground heat
    shortwave_area_exchange: jax.Array
    accepted_steps: jax.Array
    records: jax.Array


class ClockedCarbonDay(NamedTuple):
    land: object
    clock: object
    carbon: DailyCarbonState
    ledger: DayLedger
    failed: jax.Array  # sticky; physical stores and buffers retain accepted prefix


class ClockedCarbonAccumulation(NamedTuple):
    state: ClockedCarbonDay
    committed: jax.Array


def initialize_clocked_carbon_day(land,clock,carbon_template):
    """Start a pointwise patch day with explicit cohort capacities.

    The host may reset buffers only after committing the preceding full
    daily transition and retaining its litter/pending-carbon receipts.
    Use vmap for independent patches; this clock transaction is scalar.
    """
    zero=jnp.zeros_like(jnp.asarray(carbon_template.gross))
    carbon=DailyCarbonState(zero,zero,zero,zero)
    z=jnp.asarray(0.,dtype=jnp.result_type(zero,1.));i=jnp.asarray(0,jnp.int32)
    return ClockedCarbonDay(land,clock,carbon,DayLedger(*(z for _ in range(8)),i,i),jnp.asarray(False))


def accumulate_clocked_record(day,record,*,active=True,day_seconds=86400.):
    """Commit record land/clock, carbon and independent receipts together.

    A successful physical packet is still rejected if its carbon totals,
    horizon or clock sequence are invalid. Rejected optical packets can hold
    nonzero diagnostic interval integrals; those must never reach the buffer.
    Counter checks also reject duplicate/reordered packets. Failure is sticky
    until the host retries the day from a checkpoint; no later record repairs
    a skipped interval by advancing the clock over a gap.
    """
    interval=record.interval;rates=interval.integrated_rates
    if not isinstance(rates,(VegetationSnowRates,VegetationRecordRates)):
        raise ValueError('clocked carbon day requires carbon and shortwave record receipts')
    if jnp.ndim(record.committed)!=0 or jnp.ndim(day.clock.step)!=0:
        raise ValueError('clocked carbon day is pointwise; use vmap for patches')
    ledger=day.ledger;dt=interval.elapsed
    carbon=accumulate_carbon_totals(day.carbon,CohortCarbonTotals(*rates.carbon),dt,
        active=active,day_seconds=day_seconds)
    sw=rates.shortwave
    values=(ledger.elapsed+dt,ledger.water_input+interval.water_input,
        ledger.water_loss+interval.water_loss,ledger.energy_input+interval.energy_input,
        ledger.energy_output+interval.energy_output,ledger.optical_shortwave+sw.optical_absorbed,
        ledger.thermal_shortwave+sw.thermal_absorbed,ledger.shortwave_area_exchange+sw.area_exchange)
    new_ledger=DayLedger(*values,ledger.accepted_steps+interval.accepted_steps,ledger.records+1)
    finite=jnp.all(jnp.stack([jnp.isfinite(x) for x in values]))
    coherent=jnp.all(jnp.where(active,jnp.abs(day.carbon.elapsed-ledger.elapsed)<1e-8,True))
    valid=(~day.failed&record.committed&interval.valid&interval.completed&jnp.all(carbon.valid)&coherent
        &jnp.isfinite(dt)&(dt>0.)&(ledger.elapsed>=0.)&(new_ledger.elapsed<=day_seconds+1e-8)
        &(record.clock.step==day.clock.step+1)&finite
        &jnp.isfinite(sw.optical_absorbed)&(sw.optical_absorbed>=0.)
        &jnp.isfinite(sw.thermal_absorbed)&(sw.thermal_absorbed>=0.)
        &jnp.isfinite(sw.area_exchange)
        &(jnp.abs(sw.thermal_absorbed-sw.optical_absorbed-sw.area_exchange)<=1e-6*dt))
    candidate=ClockedCarbonDay(interval.state,record.clock,carbon.state,new_ledger,jnp.asarray(False))
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,day)
    selected=selected._replace(failed=day.failed|~valid)
    return ClockedCarbonAccumulation(selected,valid)
