import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.snow_area import covered_snow_step
from gpu_ctsm.biogeophys.snow import snow_step
from gpu_ctsm.biogeophys.phase_change import enthalpy
from gpu_ctsm.state.hydrology import SnowState,SnowLayers,SurfaceWater
from gpu_ctsm.driver.fractional_land import FractionalCanopyPatches,FractionalSurfaceInputs,fractional_land_step
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology

SURFACES=FractionalSurfaceInputs(jnp.array([.4,.4,.2]),jnp.array([50.,20.,30.]),jnp.array([.96,.99,.97]))
STATE=INITIAL._replace(snow=SnowState(10.,enthalpy(268.,0.,10.),.05),surface=SurfaceWater(2.,4188.*2.),
    soil=INITIAL.soil._replace(temperature=jnp.array([278.,280.,282.,284.])))


def advance(state=STATE,solar=1.,surfaces=SURFACES,**options):
    surfaces=surfaces._replace(absorbed_shortwave=surfaces.absorbed_shortwave*solar)
    return fractional_land_step(GRID,state,HYDRAULICS,THERMAL,
        FORCING._replace(ground_shortwave=jnp.sum(surfaces.fraction*surfaces.absorbed_shortwave)),
        INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,surfaces,
        phase_change_model=None,**options)


def test_covered_snow_matches_explicit_local_solve_and_uncovered_rain_heat():
    state=SnowState(4.,enthalpy(268.,0.,4.),.02)
    f=.25
    out=jax.jit(covered_snow_step)(state,f,.001,.0001,280.,278.,10.,1800.)
    local=snow_step(SnowState(*(v/f for v in state)),.001,.0001/f,280.,278.,10./f,1800.)
    assert out.valid and local.valid
    np.testing.assert_allclose(out.state,jnp.array(local.state)*f,atol=1e-10)
    np.testing.assert_allclose(out.ground_heat,local.ground_heat*f,atol=1e-10)
    expected=f*local.drainage+(1.-f)*.001
    np.testing.assert_allclose(out.drainage,expected,atol=1e-14)
    np.testing.assert_allclose(out.drainage*(out.drainage_temperature-273.15),
        f*local.drainage*(local.drainage_temperature-273.15)+(1.-f)*.001*(280.-273.15),atol=1e-12)
    assert not covered_snow_step(state,0.,0.,0.,280.,278.,0.,1800.).valid


def test_three_surface_land_root_mass_energy_and_distinct_temperatures():
    out=jax.jit(advance)()
    assert out.valid
    assert out.surface_temperature.shape==(3,)
    assert jnp.max(out.surface_temperature)-jnp.min(out.surface_temperature)>1.
    assert abs(out.water.water_residual)<1e-8
    assert abs(out.energy_residual)<1e-4
    assert np.max(np.abs(out.surface_residual))<1e-6
    assert out.ground.local.evaporation.shape==(3,)
    np.testing.assert_allclose(out.ground.total.evaporation,
        jnp.sum(SURFACES.fraction*out.ground.local.evaporation),atol=1e-14)
    # With no mosaic the canopy exchange is already column-area; ground totals
    # are column means. History stores their sum, positive to the atmosphere.
    np.testing.assert_allclose(out.surface_sensible_heat,
        out.canopy.energy.exchange.sensible_heat+out.ground.total.sensible_heat,atol=1e-12)
    assert jnp.all(jnp.isfinite(out.surface_latent_heat))


def test_single_bare_surface_matches_existing_land_step():
    from gpu_ctsm.driver.land import land_step
    surfaces=FractionalSurfaceInputs(jnp.array([1.,0.,0.]),jnp.array([70.,0.,0.]),jnp.full(3,INPUT.ground_emissivity))
    new=jax.jit(lambda:advance(INITIAL,surfaces=surfaces))()
    old=jax.jit(lambda:land_step(GRID,INITIAL,HYDRAULICS,THERMAL,FORCING,INPUT,TRANSFER,physiology,
        ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,phase_change_model=None))()
    assert new.valid and old.valid
    np.testing.assert_allclose(new.state.soil.temperature,old.state.soil.temperature,atol=1e-7)
    np.testing.assert_allclose(new.state.soil.liquid,old.state.soil.liquid,atol=1e-8)
    np.testing.assert_allclose(new.canopy.energy.temperature,old.canopy.energy.temperature,atol=1e-7)


def test_two_canopies_share_one_soil_column():
    from gpu_ctsm.biogeophys.root_profiles import PFTRootBoundary, RootDistribution
    from gpu_ctsm.state.hydrology import CanopyWater

    weights = jnp.array([.7, .3])
    surfaces = FractionalSurfaceInputs(jnp.array([1., 0., 0.]), jnp.array([55., 0., 0.]),
                                       jnp.full(3, INPUT.ground_emissivity))
    root = PFTRootBoundary(RootDistribution(jnp.array(.8), ROOTS, jnp.array(True)),
                           jnp.array(.8), None, None, jnp.array(True))

    def step(relative_solar):
        def prepare(slot):
            local = INPUT._replace(absorbed_shortwave=INPUT.absorbed_shortwave * relative_solar[slot])
            return local, TRANSFER, None, root, INPUT.air_temperature, surfaces.absorbed_shortwave

        patches = FractionalCanopyPatches(weights, CanopyWater(jnp.zeros(2), jnp.zeros(2)),
            prepare, lambda slot, t, q, rb, stress: physiology(t, q, rb, stress))
        return advance(INITIAL, surfaces=surfaces, patches=patches)

    out = jax.jit(step)(jnp.array([1., .75]))
    assert out.valid
    assert out.canopy.energy.temperature[0] > out.canopy.energy.temperature[1]
    assert out.state.soil.temperature.shape == INITIAL.soil.temperature.shape
    assert abs(out.water.water_residual) < 1e-8
    assert abs(out.energy_residual) < 1e-4
    # Patch canopy fluxes use vegetated area and patch weights; ground totals
    # are already column means.
    np.testing.assert_allclose(out.surface_sensible_heat,
        weights @ out.canopy.energy.exchange.sensible_heat+out.ground.total.sensible_heat,
        atol=1e-12)


def test_layered_snow_and_short_trajectory_gradient_batch():
    layered=STATE._replace(snow=SnowLayers(jnp.array([4.,6.,0.]),
        enthalpy(jnp.array([268.,270.,273.15]),0.,jnp.array([4.,6.,0.])),
        jnp.array([.02,.03,0.])))
    out=jax.jit(advance)(layered)
    assert out.valid
    assert abs(out.energy_residual)<1e-4 and out.state.snow.water.shape==(3,)
    def trajectory(solar):
        def step(state,_):
            result=advance(state,solar)
            return result.state,(result.valid,result.energy_residual)
        final,(valid,budget)=jax.lax.scan(step,STATE,jnp.arange(2))
        return final.soil.temperature[0],jnp.all(valid),budget
    f=jax.jit(trajectory)
    assert f(1.)[1]
    eps=1e-3
    np.testing.assert_allclose(jax.jit(jax.grad(lambda solar:trajectory(solar)[0]))(1.),
        (f(1.+eps)[0]-f(1.-eps)[0])/(2*eps),rtol=1e-4,atol=1e-8)
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.asarray(x))),STATE)
    out=jax.jit(advance)(batch)
    assert np.all(out.valid) and out.surface_temperature.shape==(2,3)


def test_fractional_frozen_soil_snow_and_pond_phase_budgets():
    from gpu_ctsm.biogeophys.phase_change import supercooled_liquid
    from gpu_ctsm.state.soil import SoilState
    t=jnp.array([268.,276.,278.,278.]);total=INITIAL.soil.liquid
    liquid=supercooled_liquid(t,total,.45,GRID.thickness,120.,4.)
    state=STATE._replace(soil=SoilState(t,liquid,total-liquid),surface=SurfaceWater(2.,0.))
    inputs=INPUT._replace(air_temperature=268.,air_humidity=.001,incoming_longwave=240.,absorbed_shortwave=0.)
    surfaces=SURFACES._replace(absorbed_shortwave=jnp.zeros(3))
    out=jax.jit(lambda: fractional_land_step(GRID,state,HYDRAULICS,THERMAL,
        FORCING._replace(rain=0.,air_temperature=268.,ground_shortwave=0.),
        inputs,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,surfaces,
        phase_change_model='clapp_hornberger',pond_freezing=True))()
    assert out.valid
    assert out.water.surface.frozen_water>0.
    assert abs(out.energy_residual)<1e-4 and abs(out.water.water_residual)<1e-8


def test_canopy_temperature_bounds_reach_builtin_solver():
    # The production keyword is threaded through the fractional step to the
    # built-in canopy energy solver: an out-of-range window is rejected and a
    # valid explicit window leaves this cool nominal solve bit-identical.
    with pytest.raises(ValueError,match='bounds'):
        jax.jit(lambda:advance(canopy_temperature_bounds=(230.,351.)))()
    nominal=jax.jit(advance)()
    bounded=jax.jit(lambda:advance(canopy_temperature_bounds=(230.,350.)))()
    np.testing.assert_array_equal(bounded.surface_temperature,nominal.surface_temperature)
