import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.driver.snow_record import prepare_record_snow_optics,commit_evolving_snow_interval
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
from test_source_snow_evolving import START,integrate
from test_snow_optical_proposal import tables
from test_water_cycle import GRID
from test_radiation_clock import prepare as prepare_canopy


@pytest.fixture(scope='module')
def completed():return jax.jit(integrate)(START)


def proposal(interval,tables):
    rad,fits,params=tables
    return prepare_record_snow_optics(interval,GRID,17,.7,298.,fits,params,rad,
        shape='hexagonal_plate',bc_internal=True,dust_internal=False)


def test_record_aging_and_fixed_rate_lookup(completed,tables):
    assert completed.valid
    original=completed.state.snow_optics
    out=jax.jit(lambda interval:proposal(interval,tables))(completed)
    assert out.valid&out.memory_valid
    assert jnp.all(out.memory.radius[original.active]>original.optics.radius[original.active])
    # Controlled cumulative refreezing mass in the bottom fixed slot tests
    # the average-rate / record-duration contract independently of heat.
    totals=completed.integrated_rates._replace(refreeze_fixed=jnp.zeros(5).at[-1].set(.12))
    changed=proposal(completed._replace(integrated_rates=totals),tables)
    bottom=int(jnp.sum(original.active))-1
    fraction=.12/completed.state.land.snow.water[bottom]
    expected=out.memory.radius[bottom]*(1.-fraction)+tables[2].refrozen*fraction
    assert changed.valid
    np.testing.assert_allclose(changed.memory.radius[bottom],expected,rtol=1e-12)
    bad=completed.integrated_rates._replace(refreeze_fixed=-jnp.ones(5))
    assert not proposal(completed._replace(integrated_rates=bad),tables).memory_valid


def test_record_commit_keeps_aged_memory_inside_evolving_state(completed,tables):
    out=proposal(completed,tables)
    geometry=prepare_canopy().radiation_geometry
    clock=cold_radiation_clock(geometry,ground=out.ground,snow_capacity=5)
    candidate=geometry._replace(ground_albedo_direct=out.ground.direct,ground_albedo_diffuse=out.ground.diffuse)
    accepted=jax.jit(commit_evolving_snow_interval)(completed,START,clock,candidate,True,out)
    assert accepted.committed&accepted.clock.snow_initialized
    jax.tree.map(np.testing.assert_array_equal,accepted.interval.state.snow_optics.optics,out.memory)
    jax.tree.map(np.testing.assert_array_equal,accepted.memory,out.memory)
    np.testing.assert_array_equal(accepted.interval.state.snow_optics.temperature,completed.state.snow_optics.temperature)
    failed=commit_evolving_snow_interval(completed,START,clock,candidate,True,out._replace(memory_valid=False))
    assert not failed.committed
    jax.tree.map(np.testing.assert_array_equal,failed.interval.state,START)
    jax.tree.map(np.testing.assert_array_equal,failed.clock,clock)


def test_actual_exhausted_controller_cannot_age_or_commit_record(tables):
    exhausted=jax.jit(lambda s:integrate(s,attempts=1,reject_long=True))(START)
    assert exhausted.exhausted&~exhausted.completed&~exhausted.valid
    assert exhausted.elapsed==0
    jax.tree.map(lambda x:np.testing.assert_array_equal(x,jnp.zeros_like(x)),exhausted.integrated_rates)
    out=proposal(exhausted,tables)
    assert not out.memory_valid
    geometry=prepare_canopy().radiation_geometry
    clock=cold_radiation_clock(geometry,ground=out.ground,snow_capacity=5)
    candidate=geometry._replace(ground_albedo_direct=out.ground.direct,ground_albedo_diffuse=out.ground.diffuse)
    rejected=commit_evolving_snow_interval(exhausted,START,clock,candidate,True,out)
    assert not rejected.committed
    jax.tree.map(np.testing.assert_array_equal,rejected.interval.state,START)
