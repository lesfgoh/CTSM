"""Actual leaf/carbon, source-snow, optical and deferred drainage producer."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_source_vegetated_record import tables,cold,coupled,PARAMETERS,LAYERED
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
from gpu_ctsm.driver.snow_record import initialize_evolving_snow
from gpu_ctsm.driver.vegetation_snow_record import SnowRecordParameters,VegetationSnowRates
from gpu_ctsm.state.snow_cover import SnowCoverState
from test_non_aquifer_drainage import P,PP


@pytest.fixture(scope='module')
def completed(tables):
    rad,fits,grain=tables
    state,clock,_=cold.initial_conditions(snow=0.,ground_optics=True)
    state=state._replace(land=state.land._replace(snow=LAYERED.snow),cover=SnowCoverState(.4,.4,.09,100.))
    state=initialize_evolving_snow(state,grain.minimum)
    clock=cold_radiation_clock(clock.geometry,ground=clock.ground,snow_capacity=5)
    record=jax.tree.map(lambda x:x[24],coupled.records())
    config=SnowRecordParameters(PARAMETERS,17,fits,grain,rad,
        shape='hexagonal_plate',bc_internal=True,dust_internal=False)
    advance=jax.jit(lambda state,clock:coupled.integrate_with_clock(state,coupled.PLANTS,
        record,record,clock,True,max_attempts=16,phase_change_model='clapp_hornberger',
        source_snow=config,non_aquifer_parameters=P,perched_parameters=PP))
    return state,clock,record,advance,advance(state,clock)


def test_real_leaf_snow_and_optics_receipts_survive_deferred_drainage(completed):
    state,clock,record,advance,out=completed
    assert out.committed and out.interval.valid and out.clock.step==1
    assert out.interval.accepted_steps>=2
    assert isinstance(out.interval.integrated_rates,VegetationSnowRates)
    physical=out.interval.endpoint
    assert physical.water.source_record.valid
    assert physical.water.source_record.accepted_steps==out.interval.accepted_steps
    assert physical.water.aquifer.drainage is not None
    totals=out.interval.integrated_rates
    assert totals.carbon.gross.shape==(2,) and jnp.all(jnp.isfinite(jnp.array(totals.carbon)))
    assert totals.snow.refreeze_fixed.shape==(5,)
    np.testing.assert_allclose(totals.shortwave.thermal_absorbed-totals.shortwave.optical_absorbed,
        totals.shortwave.area_exchange,atol=1e-7)
    assert abs(out.interval.water_residual)<1e-7 and abs(out.interval.energy_residual)<1e-4
    jax.tree.map(np.testing.assert_array_equal,out.interval.state.snow_optics.optics,out.memory)


def test_failed_cached_optics_cannot_commit_prefix_clock_or_buffers(completed):
    state,clock,record,advance,first=completed
    bad=clock._replace(ground=clock.ground._replace(valid=False))
    out=advance(state,bad)
    assert not out.committed and not out.interval.valid
    jax.tree.map(np.testing.assert_array_equal,out.interval.state,state)
    jax.tree.map(np.testing.assert_array_equal,out.clock,bad)
    jax.tree.map(lambda x:np.testing.assert_array_equal(x,jnp.zeros_like(x)),out.interval.integrated_rates)


def test_actual_clock_carbon_optics_and_soil_gas_share_one_acceptance(completed):
    from test_biogeochemical_record import setup
    from gpu_ctsm.driver.clocked_carbon_day import initialize_clocked_carbon_day
    from gpu_ctsm.driver.biogeochemical_record import BiogeochemicalRecordCheckpoint
    from gpu_ctsm.driver.physical_biogeochemical_record import accept_physical_biogeochemical_record
    from gpu_ctsm.state.carbon import CohortCarbonRates
    state,clock,record,advance,packet=completed
    old,_,held=setup()
    day=initialize_clocked_carbon_day(state,clock,CohortCarbonRates(*(jnp.zeros(2) for _ in range(3))))
    checkpoint=BiogeochemicalRecordCheckpoint(day,old.biogeochemistry)
    physical=packet.interval.endpoint
    held=held._replace(water_stores=held.water_stores._replace(aquifer_baseline=jnp.atleast_1d(state.land.aquifer.water)))
    accept=jax.jit(lambda held:accept_physical_biogeochemical_record(checkpoint,packet,held,
        physical.water,coupled.GRID,coupled.HYDRAULICS,physical_timestep=1800.,
        ground_temperature=physical.state.soil.temperature[0],supplemental_nitrogen=True))
    out=accept(held)
    assert out.committed and out.checkpoint.day.clock.step==1
    assert out.checkpoint.day.ledger.records==1 and out.checkpoint.day.ledger.elapsed==1800.
    np.testing.assert_allclose(out.checkpoint.day.carbon.gross,packet.interval.integrated_rates.carbon.gross)
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint.day.land.snow_optics,packet.interval.state.snow_optics)
    bad=held._replace(gas_forcing=held.gas_forcing._replace(atmosphere=jnp.array([jnp.nan,8.6])))
    failed=accept(bad)
    assert not failed.committed and failed.checkpoint.day.failed
    jax.tree.map(np.testing.assert_array_equal,failed.checkpoint.biogeochemistry,checkpoint.biogeochemistry)
    for field in ['land','clock','carbon','ledger']:
        jax.tree.map(np.testing.assert_array_equal,getattr(failed.checkpoint.day,field),getattr(checkpoint.day,field))
