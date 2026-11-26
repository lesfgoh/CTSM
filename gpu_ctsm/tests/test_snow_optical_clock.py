from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock,update_radiation_clock
from gpu_ctsm.driver.snow_optics import commit_snow_clocked_interval
from gpu_ctsm.state.snow_optics import cold_snow_optical_memory
from gpu_ctsm.radiation.snow_absorption import snow_layer_shortwave
from test_radiation_clock import prepare as prepare_canopy
from test_snow_optical_proposal import tables,prepare,initial,CASES


class Interval(NamedTuple):
    state: object
    valid: jax.Array
    completed: jax.Array


def setup(tables):
    source,land=initial(CASES[0])
    _,thermal,proposal=prepare(source,land,tables)
    geometry=prepare_canopy().radiation_geometry
    candidate=geometry._replace(ground_albedo_direct=proposal.ground.direct,
        ground_albedo_diffuse=proposal.ground.diffuse)
    clock=cold_radiation_clock(geometry,ground=proposal.ground,snow_capacity=5)
    memory=cold_snow_optical_memory(source.active,tables[2].minimum)
    return source,land,proposal,Interval(thermal.state,jnp.asarray(True),jnp.asarray(True)),candidate,clock,memory


def equal(a,b):jax.tree.map(np.testing.assert_array_equal,a,b)


def test_cold_special_hold_refresh_and_microphysical_memory(tables):
    source,land,proposal,interval,candidate,clock,memory=setup(tables)
    first=jax.jit(commit_snow_clocked_interval)(interval,land,memory,clock,candidate,False,proposal)
    assert first.committed&~first.clock.snow_initialized
    assert first.clock.step==1 and first.clock.updates==1
    equal(first.memory,proposal.memory)
    equal(first.clock.snow,clock.snow)
    equal(first.clock.ground,clock.ground)
    assert not first.clock.snow.physical_valid
    # Initialized coefficient slots retain source spval, not invented zeros.
    assert jnp.all(first.clock.snow.absorption==1e36)
    fallback=snow_layer_shortwave(first.clock.snow.absorption,first.clock.snow.active,
        jnp.array([True,False,False,False,False]),jnp.array([100.,50.]),jnp.array([20.,30.]),200.,200.,.2)
    assert fallback.valid&fallback.redistributed
    np.testing.assert_allclose(fallback.current_absorbed,[120.,0.,0.,0.,0.,80.])
    full=commit_snow_clocked_interval(interval,land,first.memory,first.clock,candidate,True,proposal)
    assert full.committed&full.clock.snow_initialized
    equal(full.clock.snow,proposal.radiation)
    equal(full.clock.ground,proposal.ground)
    _,thermal,new=prepare(source._replace(radius=source.radius+100.),land,tables)
    next_candidate=candidate._replace(ground_albedo_direct=new.ground.direct,ground_albedo_diffuse=new.ground.diffuse)
    held=commit_snow_clocked_interval(interval._replace(state=thermal.state),interval.state,full.memory,
        full.clock,next_candidate,False,new)
    assert held.committed and held.clock.step==3 and held.clock.updates==2
    equal(held.clock.snow,full.clock.snow)
    equal(held.clock.ground,full.clock.ground)
    equal(held.memory,new.memory)
    assert not jnp.array_equal(held.memory.radius,full.memory.radius)


def test_invalid_snow_or_interval_rolls_back_every_store(tables):
    _,land,proposal,interval,candidate,clock,memory=setup(tables)
    for bad in (proposal._replace(valid=False,radiation=proposal.radiation._replace(valid=False)),
                proposal._replace(radiation=proposal.radiation._replace(albedo=proposal.radiation.albedo+.01))):
        rejected=commit_snow_clocked_interval(interval,land,memory,clock,candidate,True,bad)
        assert not rejected.committed
        equal(rejected.interval.state,land);equal(rejected.clock,clock);equal(rejected.memory,memory)
    for failed in (interval._replace(valid=False),interval._replace(completed=False)):
        rejected=commit_snow_clocked_interval(failed,land,memory,clock,candidate,True,proposal)
        assert not rejected.committed
        equal(rejected.interval.state,land);equal(rejected.clock,clock);equal(rejected.memory,memory)
    invalid_memory=proposal._replace(memory_valid=False)
    rejected=commit_snow_clocked_interval(interval,land,memory,clock,candidate,False,invalid_memory)
    assert not rejected.committed
    equal(rejected.clock,clock);equal(rejected.memory,memory)


def test_unscheduled_invalid_rt_is_unused_and_quality_policy_is_explicit(tables):
    _,land,proposal,interval,candidate,clock,memory=setup(tables)
    invalid=proposal._replace(valid=False,radiation=proposal.radiation._replace(valid=False))
    held=commit_snow_clocked_interval(interval,land,memory,clock,candidate,False,invalid)
    assert held.committed and not held.clock.snow_initialized
    equal(held.memory,proposal.memory)
    poor=proposal._replace(radiation=proposal.radiation._replace(physical_valid=False))
    strict=commit_snow_clocked_interval(interval,land,memory,clock,candidate,True,poor)
    assert not strict.committed
    allowed=commit_snow_clocked_interval(interval,land,memory,clock,candidate,True,poor,validity_policy='source')
    assert allowed.committed&allowed.clock.snow_initialized
    assert not allowed.clock.snow.physical_valid
    rejected=commit_snow_clocked_interval(interval,land,allowed.memory,allowed.clock,candidate,False,proposal)
    assert not rejected.committed
    equal(rejected.clock,allowed.clock)
    held_source=commit_snow_clocked_interval(interval,land,allowed.memory,allowed.clock,candidate,False,
        proposal,validity_policy='source')
    assert held_source.committed
    equal(held_source.clock.snow,allowed.clock.snow)
    with pytest.raises(ValueError,match='capacities'):
        update_radiation_clock(clock,candidate,True,ground=proposal.ground,
            snow=proposal.radiation._replace(active=jnp.ones(4,bool)))


def test_scheduled_ground_gradient_and_held_cache_derivative(tables):
    source,land,proposal,interval,candidate,clock,memory=setup(tables)
    def response(scale,due):
        _,thermal,proposed=prepare(source._replace(aerosol=source.aerosol*scale),land,tables)
        geometry=candidate._replace(ground_albedo_direct=proposed.ground.direct,ground_albedo_diffuse=proposed.ground.diffuse)
        result=commit_snow_clocked_interval(interval._replace(state=thermal.state),land,memory,
            clock,geometry,due,proposed)
        return jnp.sum(result.clock.ground.direct)
    refreshed=jax.jit(lambda x:response(x,True))
    gradient=jax.jit(jax.grad(lambda x:response(x,True)))(1.)
    fd=(refreshed(1.0001)-refreshed(.9999))/.0002
    assert gradient<0
    np.testing.assert_allclose(gradient,fd,rtol=2e-5,atol=1e-9)
    assert jax.jit(jax.grad(lambda x:response(x,False)))(1.)==0


def test_cold_microphysics_distinguishes_empty_and_unresolved_snow():
    empty=cold_snow_optical_memory(jnp.zeros(5,bool),54.)
    unresolved=cold_snow_optical_memory(jnp.zeros(5,bool),54.,unresolved_snow_water=.01)
    resolved=cold_snow_optical_memory(jnp.array([True,True,False,False,False]),54.)
    assert empty.unresolved_radius==0
    assert unresolved.unresolved_radius==54.
    np.testing.assert_array_equal(empty.radius,jnp.zeros(5))
    np.testing.assert_array_equal(resolved.radius,[54.,54.,0.,0.,0.])
    assert jnp.all(resolved.aerosol==0)
