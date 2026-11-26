import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.phase_change import enthalpy,supercooled_liquid
from gpu_ctsm.state.hydrology import SnowState,SnowLayers,SurfaceWater
from gpu_ctsm.state.soil import SoilState
from gpu_ctsm.state.evolving_land import EvolvingLandState
from gpu_ctsm.state.snow_cover import SnowCoverState
from gpu_ctsm.driver.water_cycle import water_cycle_step
from gpu_ctsm.driver.evolving_land import evolving_land_step
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL,INTERCEPTION,AQUIFER,BOUNDARY
from test_land import INPUT,FORCING,TRANSFER,physiology
from test_evolving_land import PARAMS,EMISS


def test_unresolved_melt_returns_to_pond_without_entering_soil_water():
    state=INITIAL._replace(snow=SnowState(.2,-333700.*.2,.001))
    boundary=BOUNDARY._replace(soil_evaporation=0.,transpiration=0.,soil_heat=20.)
    out=jax.jit(lambda s:water_cycle_step(GRID,s,HYDRAULICS,THERMAL,boundary,ROOTS,-150000.,-500.,
        1.5,.3,1800.,INTERCEPTION,AQUIFER,phase_change_model='clapp_hornberger',
        snow_fraction=0.,unresolved_snow_mask=True))(state)
    assert out.valid
    assert out.soil.snow_melt>0.
    np.testing.assert_allclose(out.state.surface.water,out.soil.snow_melt,atol=1e-10)
    np.testing.assert_allclose(out.state.snow.water+out.soil.snow_melt,.2,atol=1e-10)
    assert abs(out.water_residual)<1e-8 and abs(out.soil.energy_residual)<1e-5


def cold_state(layered=False):
    t=jnp.array([268.,276.,278.,278.]);total=INITIAL.soil.liquid
    liquid=supercooled_liquid(t,total,.45,GRID.thickness,120.,4.)
    land=INITIAL._replace(soil=SoilState(t,liquid,total-liquid),surface=SurfaceWater(2.,0.))
    if layered:land=land._replace(snow=SnowLayers(jnp.zeros(3),jnp.zeros(3),jnp.zeros(3)))
    return EvolvingLandState(land,SnowCoverState(0.,0.,0.,0.),0.)


def cold_step(state,heat=0.):
    return evolving_land_step(GRID,state,HYDRAULICS,THERMAL,
        FORCING._replace(rain=0.,air_temperature=268.,ground_shortwave=0.),
        INPUT._replace(air_temperature=268.,air_humidity=.001,incoming_longwave=240.,absorbed_shortwave=heat),
        TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
        PARAMS,jnp.zeros(3),EMISS,phase_change_model='clapp_hornberger',pond_freezing=True)


def test_pond_ice_acquires_unresolved_state_and_survives_next_step():
    first=jax.jit(cold_step)(cold_state())
    assert first.valid and first.state.unresolved_snow
    assert first.state.land.snow.water>0. and first.fractions.snow_flux==0.
    np.testing.assert_allclose(first.state.land.snow.enthalpy,
        enthalpy(first.state.land.soil.temperature[0],0.,first.state.land.snow.water),atol=1e-6)
    second=jax.jit(cold_step)(first.state)
    assert second.valid and second.state.unresolved_snow
    assert abs(first.energy_residual)<1e-4 and abs(second.energy_residual)<1e-4
    assert abs(second.water_residual)<1e-8


def test_unresolved_thaw_melt_out_and_following_pond_step_close_land_ledgers():
    state=EvolvingLandState(INITIAL._replace(
        soil=INITIAL.soil._replace(temperature=jnp.array([273.15,278.,280.,282.])),
        snow=SnowState(.2,-333700.*.2,.001),surface=SurfaceWater(0.,0.)),
        SnowCoverState(0.,0.,.001,.2),0.,True)
    def warm(state):
        return evolving_land_step(GRID,state,HYDRAULICS,THERMAL,FORCING._replace(rain=0.),
            INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
            PARAMS,jnp.array([100.,0.,0.]),EMISS,phase_change_model='clapp_hornberger',pond_freezing=True)
    out=jax.jit(warm)(state)
    assert out.valid
    assert out.state.land.snow.water==0. and not out.state.unresolved_snow
    assert out.land.water.soil.snow_melt>0. and out.state.land.surface.water>0.
    next_step=jax.jit(warm)(out.state)
    assert next_step.valid and next_step.fractions.pond>0.
    assert abs(out.energy_residual)<1e-4 and abs(next_step.energy_residual)<1e-4
    assert abs(next_step.water_residual)<1e-8


def test_unresolved_padded_snow_batch_and_cold_step_gradient():
    state=cold_state(layered=True)
    first=jax.jit(cold_step)(state)
    assert first.valid and first.state.unresolved_snow
    assert first.state.land.snow.water.shape==(3,)
    assert jnp.all(first.state.land.snow.water[1:]==0.)
    following=jax.jit(cold_step)(first.state)
    assert following.valid
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.asarray(x))),cold_state())
    out=jax.jit(cold_step)(batch)
    assert jnp.all(out.valid) and out.state.unresolved_snow.shape==(2,)
    f=lambda heat:cold_step(cold_state(),heat).state.land.soil.temperature[0]
    eps=1e-3
    np.testing.assert_allclose(jax.jit(jax.grad(f))(0.),(f(eps)-f(-eps))/(2*eps),rtol=2e-4,atol=1e-7)


def test_new_snowfall_activates_resolved_cover_without_double_counting_ice():
    initial=jax.jit(cold_step)(cold_state(layered=True))
    assert initial.valid and initial.state.unresolved_snow
    def snowfall(state):
        return evolving_land_step(GRID,state,HYDRAULICS,THERMAL,
            # Enough snowfall to exceed the source column-depth threshold.
            FORCING._replace(rain=0.,snow=.003,air_temperature=268.,ground_shortwave=0.),
            INPUT._replace(air_temperature=268.,air_humidity=.001,incoming_longwave=240.,absorbed_shortwave=0.),
            TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
            PARAMS,jnp.zeros(3),EMISS,phase_change_model='clapp_hornberger',pond_freezing=True)
    out=jax.jit(snowfall)(initial.state)
    assert out.valid and out.fractions.snow_flux>0.
    assert not out.state.unresolved_snow
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-4
