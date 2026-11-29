"""Integrated store budgets and trajectory derivatives at routing boundaries."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.aquifer import AquiferParameters
from gpu_ctsm.biogeophys.canopy_hydrology import InterceptionParameters,intercept_precipitation
from gpu_ctsm.biogeophys.phase_change import supercooled_liquid
from gpu_ctsm.biogeophys.soil_grid import grid_from_interfaces
from gpu_ctsm.biogeophys.soil_hydraulics import SoilHydraulics,root_profile
from gpu_ctsm.biogeophys.soil_thermal import SoilThermalParameters
from gpu_ctsm.driver.soil_column import explicit_soil_state
from gpu_ctsm.driver.water_cycle import WaterCycleBoundary,column_canopy_water,water_cycle_step,total_water
from gpu_ctsm.state.hydrology import WaterCycleState,CanopyWater,SurfaceWater,SnowState,AquiferState
from gpu_ctsm.state.soil import SoilState

GRID=grid_from_interfaces([0.,.05,.2,.5,1.])
HYDRAULICS=SoilHydraulics(jnp.full(4,.45),jnp.full(4,.002),jnp.full(4,120.),jnp.full(4,4.))
THERMAL=SoilThermalParameters(2e6,2.,.25)
ROOTS=root_profile(GRID.interfaces,7.,1.)
INITIAL=WaterCycleState(explicit_soil_state(GRID,HYDRAULICS.porosity,jnp.array([300.,299.,298.,298.]),.65),
    CanopyWater(0.,0.),SurfaceWater(0.,0.),SnowState(0.,0.,0.),AquiferState(500.,5.,298.))
INTERCEPTION=InterceptionParameters(.1,1.,.25,43200.,1.,1.)
AQUIFER=AquiferParameters(.45,120.,4.,.05,.001,.5,1.)
BOUNDARY=WaterCycleBoundary(0.,0.,298.,3.,0.,5e-6,1e-5,0.,0.,0.,298.)


def advance(state,boundary,phase=None):
    return water_cycle_step(GRID,state,HYDRAULICS,THERMAL,boundary,ROOTS,-150000.,-500.,
        1.5,.3,1800.,INTERCEPTION,AQUIFER,phase_change_model=phase)


def test_patch_interception_feeds_a_single_water_cycle():
    weights = jnp.array([.75, .25])
    initial = CanopyWater(jnp.array([.02, .08]), jnp.zeros(2))
    state = INITIAL._replace(canopy=CanopyWater(jnp.dot(weights, initial.liquid), 0.))
    lai = jnp.array([1.5, .3])
    temperature = jnp.array([298., 301.])
    wet = jnp.array([1e-5, 0.])
    boundary = BOUNDARY._replace(rain=.001, canopy_wet_evaporation=jnp.dot(weights, wet),
                                 canopy_temperature=None)

    def step(local_wet):
        interception = intercept_precipitation(initial, boundary.rain, boundary.snow,
            boundary.air_temperature, boundary.wind, lai, .3, 1800., INTERCEPTION)
        canopy = column_canopy_water(initial, interception, local_wet, temperature, 1800., weights)
        result = water_cycle_step(GRID, state, HYDRAULICS, THERMAL, boundary, ROOTS,
            -150000., -500., lai[0], .3, 1800., INTERCEPTION, AQUIFER, canopy_water=canopy)
        return result, canopy, interception

    step = jax.jit(step)
    result, canopy, patch_flux = step(wet)
    assert result.valid
    np.testing.assert_allclose(canopy.patches.liquid, patch_flux.state.liquid - 1800. * wet)
    np.testing.assert_allclose(result.interception.rain_throughfall,
                               jnp.dot(weights, patch_flux.rain_throughfall))
    np.testing.assert_allclose(result.state.canopy.liquid, jnp.dot(weights, canopy.patches.liquid))
    np.testing.assert_allclose(result.water_residual, 0., atol=1e-9)
    assert not step(wet * 2.)[0].valid


def test_rain_drydown_trajectory_accounts_for_every_store():
    def one(state,i):
        wet=jnp.minimum(1e-5,state.canopy.liquid/1800.)
        boundary=BOUNDARY._replace(rain=jnp.where(i==1,.01,0.),canopy_wet_evaporation=wet)
        out=advance(state,boundary)
        losses=wet+boundary.soil_evaporation+boundary.transpiration+out.runoff+out.aquifer.baseflow
        return out.state,(out,losses,boundary.rain)
    final,(series,losses,rain)=jax.jit(lambda s:jax.lax.scan(one,s,jnp.arange(8)))(INITIAL)
    assert np.all(series.valid)
    assert np.any(series.runoff>0.)
    np.testing.assert_array_equal(series.state.surface.water[-3:],0.)
    np.testing.assert_allclose(series.water_residual,0.,atol=1e-9)
    np.testing.assert_allclose(total_water(final)-total_water(INITIAL),1800.*jnp.sum(rain-losses),atol=1e-9)
    np.testing.assert_allclose(series.soil.energy_residual,0.,atol=1e-5)
    np.testing.assert_allclose(series.aquifer.energy_residual,0.,atol=1e-6)


def test_cold_snow_and_frozen_column_conserve_mass_and_latent_heat():
    t=jnp.array([268.,276.,278.,278.]);total=INITIAL.soil.liquid
    liquid=supercooled_liquid(t,total,HYDRAULICS.porosity,GRID.thickness,120.,4.)
    state=INITIAL._replace(soil=SoilState(t,liquid,total-liquid))
    boundary=BOUNDARY._replace(snow=.001,air_temperature=268.,canopy_temperature=268.,wind=2.,
        soil_evaporation=0.,transpiration=0.,snow_heat=-20.)
    out=jax.jit(lambda s:advance(s,boundary,'clapp_hornberger'))(state)
    assert out.valid
    assert out.state.snow.water>0. and out.state.soil.ice[0]>0.
    np.testing.assert_allclose(out.water_residual,0.,atol=1e-9)
    np.testing.assert_allclose(out.snow.energy_residual,0.,atol=1e-5)
    np.testing.assert_allclose(out.soil.energy_residual,0.,atol=1e-5)


def test_batch_and_failed_demand_propagation():
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.asarray(x))),INITIAL)
    out=jax.jit(advance)(batch,BOUNDARY._replace(rain=jnp.array([0.,.01])))
    assert np.all(out.valid)
    assert out.state.soil.liquid.shape==(2,4)
    assert out.runoff[1]>out.runoff[0]
    impossible=jax.jit(advance)(INITIAL,BOUNDARY._replace(canopy_wet_evaporation=.1))
    assert not impossible.valid
    unknown=advance(INITIAL,BOUNDARY._replace(rain=.01,canopy_wet_evaporation=1e-5,canopy_temperature=None))
    assert not unknown.valid


def test_short_trajectory_rainfall_gradient_matches_finite_difference():
    def trajectory(rain):
        def one(state,i):
            out=advance(state,BOUNDARY._replace(rain=jnp.where(i==0,rain,0.)))
            return out.state,out.valid
        final,valid=jax.lax.scan(one,INITIAL,jnp.arange(4))
        return final.soil.liquid[0],jnp.all(valid)
    value=jax.jit(trajectory)
    assert value(.0003)[1]
    gradient=jax.jit(jax.grad(lambda rain:trajectory(rain)[0]))(.0003)
    eps=1e-7
    fd=(value(.0003+eps)[0]-value(.0003-eps)[0])/(2*eps)
    assert jnp.isfinite(gradient) and abs(gradient)>0.
    np.testing.assert_allclose(gradient,fd,rtol=2e-5,atol=1e-5)


def test_topmodel_surface_runoff_uses_accepted_water_table():
    rain = BOUNDARY._replace(rain=.0005)
    def step(state):
        return water_cycle_step(GRID, state, HYDRAULICS, THERMAL, rain, ROOTS,
            -150000., -500., 1.5, .3, 1800., INTERCEPTION, AQUIFER,
            topmodel_parameters=(.4, .2))

    out = jax.jit(step)(INITIAL)
    expected = .4 * np.exp(-.5 * .2 * 5.) * out.snow.drainage
    assert out.valid and expected > 0.
    np.testing.assert_allclose(out.surface.runoff, expected)
    np.testing.assert_allclose(out.surface.runoff_enthalpy,
        4188. * expected * (out.snow.drainage_temperature - 273.15))
    np.testing.assert_allclose(out.water_residual, 0., atol=1e-9)
