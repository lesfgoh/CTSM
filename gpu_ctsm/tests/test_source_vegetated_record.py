"""Coupled vegetation records with accepted carbon, snow and SW journals."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
from gpu_ctsm.driver.snow_record import initialize_evolving_snow
from gpu_ctsm.driver.vegetation_snow_record import SnowRecordParameters,VegetationSnowRates
from gpu_ctsm.state.hydrology import SnowLayers
from gpu_ctsm.state.snow_cover import SnowCoverState
from test_snow_optical_proposal import tables
from test_source_snow_land import PARAMETERS,LAYERED
from test_vegetated_land import coupled
import cold_vegetated_land as cold


@pytest.fixture(scope='module',params=['empty','resolved'])
def record_run(tables,request):
    rad,fits,grain=tables
    state,clock,_=cold.initial_conditions(snow=0.,ground_optics=True)
    snow=SnowLayers(*(jnp.zeros(5) for _ in range(3)))
    if request.param=='resolved':
        snow=LAYERED.snow
        state=state._replace(cover=SnowCoverState(.4,.4,.09,100.))
    state=initialize_evolving_snow(state._replace(land=state.land._replace(snow=snow)),grain.minimum)
    clock=cold_radiation_clock(clock.geometry,ground=clock.ground,snow_capacity=5)
    record=jax.tree.map(lambda x:x[24],coupled.records())
    config=SnowRecordParameters(PARAMETERS,17,fits,grain,rad,
        shape='hexagonal_plate',bc_internal=True,dust_internal=False)
    advance=jax.jit(lambda state,clock,doalb:coupled.integrate_with_clock(
        state,coupled.PLANTS,record,record,clock,doalb,max_attempts=16,
        phase_change_model='clapp_hornberger',source_snow=config))
    first=advance(state,clock,True)
    return state,clock,record,advance,first


def test_coupled_record_commits_accepted_carbon_snow_and_both_sw_journals(record_run):
    state,clock,record,advance,first=record_run
    assert first.committed and first.interval.valid and first.clock.snow_initialized
    interval=first.interval
    assert interval.elapsed==1800. and interval.accepted_steps>=2
    assert isinstance(interval.integrated_rates,VegetationSnowRates)
    totals=interval.integrated_rates
    assert totals.carbon.gross.shape==(2,)
    assert jnp.all(jnp.isfinite(jnp.array(totals.carbon)))
    assert totals.snow.refreeze_fixed.shape==(5,)
    np.testing.assert_array_equal(totals.snow.snowfall,0.)
    sw=totals.shortwave
    incoming=jnp.sum(record.direct_shortwave+record.diffuse_shortwave)
    np.testing.assert_allclose(sw.optical_absorbed,.8*incoming*interval.elapsed,rtol=1e-12)
    np.testing.assert_allclose(sw.thermal_absorbed-sw.optical_absorbed,sw.area_exchange,atol=1e-7)
    if jnp.any(state.snow_optics.active):
        assert sw.area_exchange<0.
        assert jnp.any(interval.state.snow_optics.active)
        assert jnp.any(interval.state.snow_optics.optics.radius>state.snow_optics.optics.radius)
    assert abs(interval.water_residual)<1e-7 and abs(interval.energy_residual)<1e-4
    jax.tree.map(np.testing.assert_array_equal,interval.state.snow_optics.optics,first.memory)
    assert first.clock.step==1 and first.clock.updates==1


def test_coupled_source_record_holds_optics_and_keeps_leaf_carbon(record_run):
    state,clock,record,advance,first=record_run
    second=advance(first.interval.state,first.clock,False)
    assert second.committed and second.interval.completed
    assert second.clock.step==2 and second.clock.updates==1
    jax.tree.map(np.testing.assert_array_equal,second.clock.snow,first.clock.snow)
    jax.tree.map(np.testing.assert_array_equal,second.clock.response,first.clock.response)
    assert jnp.all(second.interval.integrated_rates.carbon.gross>0.)
    assert abs(second.interval.energy_residual)<1e-4


def test_invalid_cached_optics_roll_back_land_vegetation_memory_and_rates(record_run):
    state,clock,record,advance,first=record_run
    bad=clock._replace(ground=clock.ground._replace(valid=False))
    rejected=advance(state,bad,True)
    assert not rejected.committed and not rejected.interval.valid
    assert rejected.interval.elapsed==0.
    jax.tree.map(np.testing.assert_array_equal,rejected.interval.state,state)
    jax.tree.map(np.testing.assert_array_equal,rejected.clock,bad)
    jax.tree.map(lambda x:np.testing.assert_array_equal(x,jnp.zeros_like(x)),rejected.interval.integrated_rates)
