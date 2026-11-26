import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.ground_albedo import soil_albedo,soil_albedo_from_state,ground_albedo,ground_shortwave
from gpu_ctsm.driver.vegetated_land import prepare_vegetated_land
from gpu_ctsm.driver.evolving_land import evolving_land_step
from test_vegetated_land import coupled,example,TRAITS
from test_evolving_land import START,PARAMS,INPUT,FORCING,TRANSFER,physiology,GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER,EMISS
import cold_vegetated_land as cold


def test_ground_tiles_canopy_bare_and_pond_match_normalized_radiation():
    soil=soil_albedo(.1,10)
    g=ground_albedo(soil.value,soil.value,jnp.array([.8,.5]),jnp.array([.75,.45]),.4,resolved_snow=False)
    r=jax.tree.map(lambda x:x[24],coupled.records())
    problem=jax.jit(lambda:prepare_vegetated_land(example.INITIAL,example.DENSITY,example.ALL,example.CROWN,
        example.AREA,.5,example.WIDTHS,example.OPTICS,TRAITS,r,coupled.LAND.land.soil.temperature[0],
        r.specific_humidity,coupled.LAND.land.canopy,900.,coupled.EXCHANGE,height_mode=3,leaf_mode=2,
        ground=g,resolved_snow=True))()
    assert problem.valid
    local=problem.mosaic.fraction*problem.ground_shortwave+(1.-problem.mosaic.fraction)*problem.mosaic.bare_absorbed_shortwave
    np.testing.assert_allclose(jnp.dot(jnp.array([.4,.4,.2]),local),
        jnp.sum(problem.radiation.patch_shortwave.ground_absorbed),rtol=1e-12,atol=1e-8)
    assert problem.ground_shortwave[0]>problem.ground_shortwave[1]
    np.testing.assert_array_equal(problem.ground_shortwave[0],problem.ground_shortwave[2])


def test_frozen_soil_volume_uses_liquid_and_ice_and_differentiates():
    soil=START.land.soil._replace(liquid=START.land.soil.liquid.at[0].set(1.),ice=START.land.soil.ice.at[0].set(1.))
    expected=soil_albedo(1./(1000.*GRID.thickness[0])+1./(917.*GRID.thickness[0]),10)
    actual=soil_albedo_from_state(soil,GRID,10)
    assert actual.valid
    np.testing.assert_allclose(actual.value,expected.value,rtol=1e-13)
    response=lambda mass:jnp.sum(soil_albedo_from_state(soil._replace(liquid=soil.liquid.at[0].set(mass)),GRID,10).value)
    np.testing.assert_allclose(jax.grad(response)(1.),-.8/(1000.*GRID.thickness[0]),rtol=1e-13)


def test_evolving_land_exposes_mismatched_snow_optical_and_flux_area_budget():
    soil=soil_albedo(.1,10)
    # Optical snow area .2 versus the physical state .4: do not hide the mismatch.
    g=ground_albedo(soil.value,soil.value,jnp.array([.8,.5]),jnp.array([.75,.45]),.2)
    sw=ground_shortwave(g,jnp.array([20.,20.]),jnp.array([5.,5.]))
    def run(expected):
        return evolving_land_step(GRID,START,HYDRAULICS,THERMAL,FORCING._replace(rain=0.,snow=0.),
            INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,PARAMS,
            sw.absorbed,EMISS,phase_change_model=None,expected_ground_shortwave=expected)
    out=jax.jit(run)(sw.mean_absorbed)
    assert not out.valid and abs(out.shortwave_residual)>1.
    np.testing.assert_allclose(out.shortwave_residual,jnp.dot(jnp.stack((out.fractions.bare_flux,
        out.fractions.snow_flux,out.fractions.pond)),sw.absorbed)-sw.mean_absorbed,rtol=1e-13)


def test_clocked_ground_optics_advance_with_source_snow_phase():
    land,clock,record=cold.initial_conditions(ground_optics=True)
    run=jax.jit(lambda state,memory:coupled.integrate_with_clock(state,example.INITIAL,record,record,
        memory,True,next_ground=cold.next_ground_optics,phase_change_model='clapp_hornberger'))
    for count in (1,2):
        out=run(land,clock)
        assert out.committed and out.clock.step==count and out.clock.updates==count
        assert out.clock.ground.valid and out.clock.response.physical_valid
        assert abs(out.interval.water_residual)<1e-8 and abs(out.interval.energy_residual)<1e-4
        np.testing.assert_allclose(out.clock.geometry.ground_albedo_direct,out.clock.ground.direct,rtol=0.,atol=0.)
        land,clock=out.interval.state,out.clock


def test_soil_water_through_land_and_next_ground_optics_gradient():
    land,clock,record=cold.initial_conditions(ground_optics=True)
    def response(theta):
        soil=land.land.soil._replace(liquid=land.land.soil.liquid.at[0].set(theta*1000.*coupled.GRID.thickness[0]))
        out=coupled.integrate_with_clock(land._replace(land=land.land._replace(soil=soil)),example.INITIAL,
            record,record,clock,True,next_ground=cold.next_ground_optics,phase_change_model='clapp_hornberger')
        return jnp.sum(out.clock.ground.direct)
    f=jax.jit(response);eps=1e-5
    analytic=jax.jit(jax.grad(response))(.1)
    numeric=(f(.1+eps)-f(.1-eps))/(2*eps)
    assert jnp.isfinite(analytic) and abs(analytic)>1e-4
    np.testing.assert_allclose(analytic,numeric,rtol=5e-3,atol=1e-7)
