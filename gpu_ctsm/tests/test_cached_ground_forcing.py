import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.driver.ground_radiation import cached_ground_forcing
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock,update_radiation_clock
from gpu_ctsm.biogeophys.ground_albedo import cold_ground_albedo
from test_radiation_clock import prepare as prepare_canopy
from test_snow_optical_proposal import tables,initial,CASES,prepare

DIRECT=jnp.array([100.,80.]);DIFFUSE=jnp.array([30.,20.])
FRACTION=jnp.array([.3,.6,.1]);ACTIVE=jnp.array([True,True,False,False,False])


def test_cold_cached_forcing_preserves_source_area_and_layer_fallback():
    geometry=prepare_canopy().radiation_geometry
    clock=cold_radiation_clock(geometry,ground=cold_ground_albedo(),snow_capacity=5)
    active=jnp.array([True,False,False,False,False])
    out=jax.jit(lambda c:cached_ground_forcing(c,DIRECT,DIFFUSE,.6,FRACTION,active,.2,
        budget_policy='source'))(clock)
    assert out.valid and out.layers.redistributed
    incoming=jnp.sum(DIRECT+DIFFUSE)
    np.testing.assert_allclose(out.budget.optical_absorbed,.8*incoming,rtol=1e-13)
    np.testing.assert_allclose(out.budget.thermal_absorbed,.56*incoming,rtol=1e-13)
    np.testing.assert_allclose(out.budget.area_exchange,-.24*incoming,rtol=1e-13)
    np.testing.assert_allclose(out.layers.current_absorbed[0],.6*.4*incoming,rtol=1e-13)
    np.testing.assert_allclose(out.layers.current_absorbed[-1],.4*.4*incoming,rtol=1e-13)
    assert not cached_ground_forcing(clock,DIRECT,DIFFUSE,.6,FRACTION,active,.2).valid


def test_initialized_cache_mosaic_photons_topology_and_independent_budget(tables):
    state,land=initial(CASES[0]);_,_,proposal=prepare(state,land,tables)
    geometry=prepare_canopy().radiation_geometry._replace(ground_albedo_direct=proposal.ground.direct,
        ground_albedo_diffuse=proposal.ground.diffuse)
    clock=cold_radiation_clock(geometry,ground=proposal.ground,snow_capacity=5)
    update=update_radiation_clock(clock,geometry,True,ground=proposal.ground,snow=proposal.radiation)
    assert update.valid
    clock=update.state
    out=jax.jit(lambda c:cached_ground_forcing(c,DIRECT,DIFFUSE,.6,FRACTION,ACTIVE,.2,
        budget_policy='source'))(clock)
    assert out.valid
    np.testing.assert_allclose(out.column_absorbed,.6*out.vegetated_absorbed+.4*out.bare_absorbed,rtol=1e-13)
    np.testing.assert_allclose(out.layers.current_absorbed.sum(),out.column_absorbed[1],atol=1e-10)
    np.testing.assert_allclose(out.budget.thermal_absorbed,jnp.dot(FRACTION,out.column_absorbed),atol=1e-10)
    assert abs(out.budget.area_exchange)>1e-4
    single=cached_ground_forcing(clock,DIRECT,DIFFUSE,.6,FRACTION,
        jnp.array([True,False,False,False,False]),.2,budget_policy='source')
    assert single.valid and single.layers.redistributed
    corrupted=clock._replace(response=clock.response._replace(ground_absorption=clock.response.ground_absorption+.01))
    bad=cached_ground_forcing(corrupted,DIRECT,DIFFUSE,.6,FRACTION,ACTIVE,.2,budget_policy='source')
    assert not bad.valid and abs(bad.budget.reconstruction_residual)>1e-3
    response=lambda fv:cached_ground_forcing(clock,DIRECT,DIFFUSE,fv,FRACTION,ACTIVE,.2,
        budget_policy='source').budget.thermal_absorbed
    grad=jax.grad(response)(.6);eps=1e-5
    np.testing.assert_allclose(grad,(response(.6+eps)-response(.6-eps))/(2*eps),rtol=1e-9)
    dark = update_radiation_clock(clock, geometry._replace(coszen=jnp.asarray(-.01)), True,
                                  ground=proposal.ground, snow=proposal.radiation)
    assert dark.valid
    no_snow = jnp.zeros_like(ACTIVE)
    out = cached_ground_forcing(dark.state, DIRECT, DIFFUSE, .6, jnp.array([1., 0., 0.]),
                                no_snow, 0., budget_policy='source')
    assert out.valid
    np.testing.assert_array_equal(out.column_absorbed, 0.)
    np.testing.assert_array_equal(out.bare_absorbed, 0.)
    np.testing.assert_array_equal(out.transmitted_direct, 0.)
    np.testing.assert_array_equal(out.transmitted_diffuse, 0.)
