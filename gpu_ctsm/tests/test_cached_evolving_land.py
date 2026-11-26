"""Held optics applied after evolving cover and snow activation."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.driver.evolving_land import evolving_land_step
from gpu_ctsm.driver.ground_radiation import CachedRadiationInputs,cached_ground_forcing
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
from gpu_ctsm.driver.snow_record import initialize_evolving_snow
from gpu_ctsm.biogeophys.ground_albedo import cold_ground_albedo
from gpu_ctsm.state.snow_cover import SnowCoverState
from test_radiation_clock import prepare as prepare_canopy
from test_source_snow_evolving import START,PARAMETERS,PARAMS,EMISS
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology

CLOCK=cold_radiation_clock(prepare_canopy().radiation_geometry,
    ground=cold_ground_albedo(),snow_capacity=5)
DIRECT=jnp.array([20.,20.]);DIFFUSE=jnp.array([5.,5.])


def run(state=START,forcing=FORCING,inputs=INPUT,solar=1.,policy='source',**options):
    return evolving_land_step(GRID,state,HYDRAULICS,THERMAL,forcing,inputs,TRANSFER,
        physiology,ROOTS,-150000.,-500.,60.,INTERCEPTION,AQUIFER,PARAMS,None,EMISS,
        source_topology_parameters=PARAMETERS,ground_budget_policy=policy,
        cached_radiation=CachedRadiationInputs(CLOCK,DIRECT*solar,DIFFUSE*solar),**options)


def empty():
    state=START._replace(land=START.land._replace(snow=jax.tree.map(jnp.zeros_like,START.land.snow)),
        cover=SnowCoverState(0.,0.,0.,0.),snow_optics=None)
    return initialize_evolving_snow(state,54.)


def test_cached_evolving_existing_pack_uses_current_area_and_fixed_layer_heat():
    out=jax.jit(run)()
    assert out.valid and out.cached_forcing.valid
    assert out.cached_forcing.layers.redistributed
    f=jnp.stack((out.fractions.bare_flux,out.fractions.snow_flux,out.fractions.pond))
    expected=cached_ground_forcing(CLOCK,DIRECT,DIFFUSE,1.,f,
        jnp.array([True,True,False,False,False]),out.cover_update.state.depth,budget_policy='source')
    jax.tree.map(lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-13,atol=1e-12),out.cached_forcing,expected)
    assert abs(out.shortwave_budget.area_exchange)>1.
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-4
    assert not out.land.water.snow.remapped
    strict=jax.jit(lambda:run(policy='strict'))()
    assert not strict.valid
    jax.tree.map(np.testing.assert_array_equal,out.state,strict.state)


def test_cached_evolving_empty_and_first_snow_use_post_activation_geometry():
    bare=jax.jit(lambda:run(empty()))()
    assert bare.valid
    np.testing.assert_array_equal(bare.cached_forcing.layers.current_absorbed[:-1],0.)
    forcing=FORCING._replace(rain=0.,snow=.1,air_temperature=268.)
    inputs=INPUT._replace(air_temperature=268.,air_humidity=.001,incoming_longwave=240.)
    out=jax.jit(lambda:run(empty(),forcing,inputs))()
    assert out.valid
    assert out.cached_forcing.layers.redistributed
    profile=out.cached_forcing.layers.current_absorbed
    assert profile[0]>0. and profile[-1]>0.
    np.testing.assert_array_equal(profile[1:-1],0.)
    np.testing.assert_allclose(profile[0],.6*out.cached_forcing.column_absorbed[1],rtol=1e-13)
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-4


def test_cached_evolving_rejects_ambiguous_external_layer_forcing():
    with pytest.raises(ValueError,match='supplies snow_layer_absorption'):
        run(snow_layer_absorption=jnp.zeros(6))


def test_cached_evolving_solar_gradient_through_layer_heating():
    response=lambda solar:run(solar=solar).state.land.soil.temperature[0]
    f=jax.jit(response)
    derivative=jax.jit(jax.grad(response))(1.)
    eps=1e-3
    finite=(f(1.+eps)-f(1.-eps))/(2.*eps)
    assert jnp.isfinite(derivative) and abs(derivative)>1e-10
    np.testing.assert_allclose(derivative,finite,rtol=5e-4,atol=1e-8)
