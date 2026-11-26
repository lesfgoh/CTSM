"""Atomic record consumption, duplicate detection and daily boundary guards."""
from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.state.carbon import CohortCarbonRates
from gpu_ctsm.driver.clocked_carbon_day import initialize_clocked_carbon_day,accumulate_clocked_record
from gpu_ctsm.driver.vegetation_snow_record import VegetationSnowRates,VegetationRecordRates,ShortwaveRecordRates
from gpu_ctsm.driver.snow_record import SnowRecordRates


class Clock(NamedTuple):
    step: object


class Interval(NamedTuple):
    state: object
    elapsed: object
    water_input: object
    water_loss: object
    energy_input: object
    energy_output: object
    accepted_steps: object
    valid: object
    completed: object
    integrated_rates: object


class Record(NamedTuple):
    interval: Interval
    clock: Clock
    committed: object


def initial():
    rates=CohortCarbonRates(*(jnp.zeros(2) for _ in range(3)))
    return initialize_clocked_carbon_day(jnp.array(0.),Clock(jnp.array(0)),rates)


def packet():
    rates=VegetationSnowRates(CohortCarbonRates(jnp.array([.001,.002]),jnp.array([.0002,.0003]),jnp.zeros(2)),
        SnowRecordRates(0.,jnp.zeros(5)),ShortwaveRecordRates(180000.,144000.,-36000.))
    return Record(Interval(jnp.array(1.),1800.,2.,1.,5.,3.,2,True,True,rates),Clock(jnp.array(1)),True)


def assert_preserved(actual,old):
    jax.tree.map(np.testing.assert_array_equal,actual.land,old.land)
    jax.tree.map(np.testing.assert_array_equal,actual.clock,old.clock)
    jax.tree.map(np.testing.assert_array_equal,actual.carbon,old.carbon)
    jax.tree.map(np.testing.assert_array_equal,actual.ledger,old.ledger)


def test_record_receipts_and_carbon_commit_once_and_duplicate_failure_is_sticky():
    day=initial();record=packet()
    out=jax.jit(accumulate_clocked_record)(day,record)
    assert out.committed and not out.state.failed
    np.testing.assert_array_equal(out.state.carbon.gross,record.interval.integrated_rates.carbon.gross)
    np.testing.assert_array_equal(out.state.carbon.elapsed,1800.)
    assert out.state.ledger.records==1 and out.state.ledger.accepted_steps==2
    assert out.state.ledger.thermal_shortwave-out.state.ledger.optical_shortwave==out.state.ledger.shortwave_area_exchange
    duplicate=jax.jit(accumulate_clocked_record)(out.state,record)
    assert not duplicate.committed and duplicate.state.failed
    assert_preserved(duplicate.state,out.state)
    next_packet=record._replace(clock=Clock(jnp.array(2)))
    stopped=accumulate_clocked_record(duplicate.state,next_packet)
    assert not stopped.committed
    assert_preserved(stopped.state,out.state)


@pytest.mark.parametrize('reason',['uncommitted','midnight','carbon','shortwave','elapsed'])
def test_rejected_record_preserves_all_prognostic_and_daily_stores(reason):
    day=initial();record=packet()
    if reason=='uncommitted':record=record._replace(committed=False)
    if reason=='midnight':
        day=day._replace(carbon=day.carbon._replace(elapsed=jnp.full(2,85500.)),
            ledger=day.ledger._replace(elapsed=85500.))
    if reason=='elapsed':day=day._replace(carbon=day.carbon._replace(elapsed=jnp.ones(2)))
    rates=record.interval.integrated_rates
    if reason=='carbon':rates=rates._replace(carbon=rates.carbon._replace(gross=-jnp.ones(2)))
    if reason=='shortwave':rates=rates._replace(shortwave=rates.shortwave._replace(area_exchange=-35999.))
    record=record._replace(interval=record.interval._replace(integrated_rates=rates))
    out=jax.jit(accumulate_clocked_record)(day,record)
    assert not out.committed and out.state.failed
    assert_preserved(out.state,day)


def test_snow_free_record_retains_shortwave_carbon_and_duplicate_guards():
    day=initial();record=packet();rates=record.interval.integrated_rates
    record=record._replace(interval=record.interval._replace(
        integrated_rates=VegetationRecordRates(rates.carbon,rates.shortwave)))
    advance=jax.jit(accumulate_clocked_record)
    out=advance(day,record)
    assert out.committed
    np.testing.assert_array_equal(out.state.carbon.gross,rates.carbon.gross)
    assert out.state.ledger.shortwave_area_exchange==-36000.
    repeated=advance(out.state,record)
    assert not repeated.committed
    assert_preserved(repeated.state,out.state)
    bad=record._replace(interval=record.interval._replace(integrated_rates=
        record.interval.integrated_rates._replace(shortwave=rates.shortwave._replace(area_exchange=0.))))
    rejected=advance(day,bad)
    assert not rejected.committed
    assert_preserved(rejected.state,day)
