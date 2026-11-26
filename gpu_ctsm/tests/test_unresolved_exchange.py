"""Thin snow exchanges phase enthalpy before shared soil heating."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.unresolved_snow import prepare_unresolved_snow
from gpu_ctsm.biogeophys.phase_change import CP_ICE,FREEZING,LATENT_FUSION,enthalpy
from gpu_ctsm.state.hydrology import SnowState,SurfaceWater
from gpu_ctsm.state.evolving_land import EvolvingLandState
from gpu_ctsm.state.snow_cover import SnowCoverState
from gpu_ctsm.driver.evolving_land import evolving_land_step
from gpu_ctsm.driver.water_cycle import water_cycle_step
from test_unresolved_routing import cold_state
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER,BOUNDARY
from test_land import INPUT,FORCING,TRANSFER,physiology
from test_evolving_land import PARAMS,EMISS


@pytest.mark.parametrize('vapor,temperature',[(.0000001,268.),(-.00001,268.),(.001/1800.,280.)])
def test_vapor_transport_has_no_orphan_energy(vapor,temperature):
    mass=.001
    snow=SnowState(mass,enthalpy(268.,0.,mass),.00001)
    out=jax.jit(prepare_unresolved_snow)(snow,0.,268.,2.,vapor,temperature,1800.)
    assert out.valid
    np.testing.assert_allclose(out.state.water,mass-vapor*1800.,atol=1e-15)
    np.testing.assert_allclose(out.state.enthalpy+1800.*(out.soil_heat_adjustment+out.vapor_enthalpy),
        snow.enthalpy,atol=1e-10)
    if out.state.water==0.:assert out.state.enthalpy==0.


def test_batched_snowfall_frost_and_supply_rejection():
    m=jnp.array([.1,.2]);snow=SnowState(m,enthalpy(268.,0.,m),m/200.)
    out=jax.jit(prepare_unresolved_snow)(snow,.00001,265.,2.,jnp.array([.00001,-.00001]),268.,1800.)
    assert jnp.all(out.valid)
    incoming=.00001*1800.*(CP_ICE*(265.-FREEZING)-LATENT_FUSION)
    np.testing.assert_allclose(out.state.enthalpy+1800.*(out.soil_heat_adjustment+out.vapor_enthalpy),
        snow.enthalpy+incoming,atol=1e-9)
    failed=prepare_unresolved_snow(snow,0.,268.,2.,1.,268.,1800.)
    assert not jnp.any(failed.valid)
    derivative=jax.grad(lambda q:prepare_unresolved_snow(snow,0.,268.,2.,q,268.,1800.).soil_heat_adjustment.sum())(.00001)
    assert jnp.isfinite(derivative)


def thin_state():
    old=cold_state()
    snow=SnowState(.2,enthalpy(old.land.soil.temperature[0],0.,.2),.001)
    return EvolvingLandState(old.land._replace(snow=snow,surface=SurfaceWater(0.,0.)),
        SnowCoverState(.2,.2,.005,.2),0.,True)


def step(state,minimum=.01,heat=0.):
    return evolving_land_step(GRID,state,HYDRAULICS,THERMAL,
        FORCING._replace(rain=0.,air_temperature=268.,ground_shortwave=0.),
        INPUT._replace(air_temperature=268.,air_humidity=.001,incoming_longwave=240.,absorbed_shortwave=heat),
        TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
        PARAMS._replace(minimum_layer_depth=minimum),jnp.zeros(3),EMISS,
        phase_change_model='clapp_hornberger',pond_freezing=True)


def test_positive_area_thin_snow_shares_soil_temperature():
    out=jax.jit(step)(thin_state())
    assert out.valid and out.state.unresolved_snow and out.fractions.snow_flux>0.
    np.testing.assert_allclose(out.land.surface_temperature[1],out.state.land.soil.temperature[0],atol=1e-6)
    assert abs(out.energy_residual)<1e-4 and abs(out.water_residual)<1e-8
    following=jax.jit(step)(out.state)
    assert following.valid and following.state.unresolved_snow


def test_source_depth_threshold_activates_pack():
    out=jax.jit(lambda s:step(s,minimum=.0001))(thin_state())
    assert out.valid and not out.state.unresolved_snow
    assert out.state.land.snow.water>0.
    assert abs(out.energy_residual)<1e-4 and abs(out.water_residual)<1e-8


def test_rain_bypasses_positive_area_unresolved_pack():
    boundary=BOUNDARY._replace(rain=.0001,snow=0.,air_temperature=280.,
        soil_evaporation=0.,transpiration=0.,soil_heat=0.,snow_heat=0.)
    out=jax.jit(lambda s:water_cycle_step(GRID,s,HYDRAULICS,THERMAL,boundary,
        ROOTS,-150000.,-500.,1.5,.3,1800.,INTERCEPTION,AQUIFER,
        phase_change_model='clapp_hornberger',snow_fraction=.2,
        unresolved_snow_mask=True))(thin_state().land)
    assert out.valid and out.unresolved_snow_mask
    np.testing.assert_allclose(out.snow.drainage,out.interception.rain_throughfall,atol=1e-12)
    assert abs(out.water_residual)<1e-8 and abs(out.soil.energy_residual)<1e-5


def test_positive_area_trajectory_gradient_matches_finite_difference():
    def response(heat):
        first=step(thin_state(),heat=heat)
        second=step(first.state,heat=heat)
        return second.state.land.soil.temperature[0]
    eps=1e-3
    value=jax.jit(jax.grad(response))(0.)
    numerical=(response(eps)-response(-eps))/(2.*eps)
    np.testing.assert_allclose(value,numerical,rtol=3e-4,atol=1e-7)
