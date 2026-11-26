"""Collapse is a conservative transition, including liquid and freezing excess."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.snow_representation import equilibrate_snow_collapse
from gpu_ctsm.biogeophys.phase_change import enthalpy,supercooled_liquid
from gpu_ctsm.state.hydrology import SnowState,SnowLayers
from gpu_ctsm.state.soil import SoilState
from gpu_ctsm.state.snow_cover import SnowCoverState
from gpu_ctsm.driver.water_cycle import water_cycle_step
from gpu_ctsm.driver.land import land_enthalpy
from test_unresolved_exchange import thin_state,step
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER,BOUNDARY


def equilibrate(snow,soil,mask=True):
    return equilibrate_snow_collapse(snow,soil,55000.,mask,.45,.05,120.,4.)


def test_collapsed_liquid_enters_soil_and_ice_melt_returns_separately():
    soil=SoilState(jnp.array([280.,285.]),jnp.array([10.,20.]),jnp.zeros(2))
    snow=SnowState(1.,-333700.*.8,.005)
    out=jax.jit(equilibrate)(snow,soil)
    assert out.valid
    np.testing.assert_allclose(out.transfer.liquid_to_soil,.2,atol=1e-12)
    np.testing.assert_allclose(out.soil.liquid[0],10.2,atol=1e-12)
    np.testing.assert_allclose(out.equilibrium.phase.meltwater,.8,atol=1e-12)
    assert out.snow.water==0. and out.equilibrium.excess_water==0.
    assert abs(out.water_residual)<1e-9 and abs(out.energy_residual)<1e-5


def test_frozen_saturated_soil_exports_excess_after_joint_phase():
    liquid=supercooled_liquid(268.,22.5,.45,.05,120.,4.)
    ice=917.*(.45*.05-liquid/1000.)
    soil=SoilState(jnp.array([268.,280.]),jnp.array([liquid,20.]),jnp.array([ice,0.]))
    snow=SnowLayers(jnp.array([1.,0.,0.]),jnp.array([-333700.*.8,0.,0.]),jnp.array([.005,0.,0.]))
    out=jax.jit(equilibrate)(snow,soil)
    assert out.valid and out.equilibrium.excess_water>0.
    np.testing.assert_allclose(out.soil.liquid[0]/1000.+out.soil.ice[0]/917.,.45*.05,atol=1e-12)
    assert abs(out.energy_residual)<1e-5 and abs(out.water_residual)<1e-9
    np.testing.assert_array_equal(out.snow.water[1:],0.)
    batch=jax.tree.map(lambda x:jnp.stack((x,x)),snow)
    result=jax.jit(equilibrate)(batch,soil,jnp.array([True,False]))
    assert jnp.all(result.valid)
    np.testing.assert_array_equal(result.snow.water[1],snow.water)
    np.testing.assert_array_equal(result.soil.temperature[1],soil.temperature)


def test_collapse_equilibrium_gradient_matches_finite_difference():
    soil=SoilState(jnp.array([268.,280.]),jnp.array([3.,20.]),jnp.array([12.,0.]))
    def response(energy):
        return equilibrate(SnowState(1.,energy,.005),soil).soil.temperature[0]
    energy=-333700.*.8
    np.testing.assert_allclose(jax.jit(jax.grad(response))(energy),
        (response(energy+1.)-response(energy-1.))/2.,rtol=1e-6,atol=1e-10)


def test_water_cycle_applies_depth_collapse_and_keeps_unresolved_state():
    old=thin_state().land
    boundary=BOUNDARY._replace(air_temperature=268.,soil_evaporation=0.,transpiration=0.,snow_heat=0.)
    advance=jax.jit(lambda s:water_cycle_step(GRID,s,HYDRAULICS,THERMAL,boundary,
        ROOTS,-150000.,-500.,1.5,.3,1800.,INTERCEPTION,AQUIFER,
        phase_change_model='clapp_hornberger',snow_fraction=.2,
        unresolved_snow_mask=False,snow_minimum_layer_depth=.01,pond_freezing=True))
    out=advance(old)
    assert out.valid and out.snow_collapse.mask and out.unresolved_snow_mask
    assert out.state.snow.water>0.
    assert abs(out.snow_collapse.water_residual)<1e-9 and abs(out.snow_collapse.energy_residual)<1e-5
    assert abs(out.water_residual)<1e-8


def test_evolving_land_collapse_then_shared_snow_step_closes_ledgers():
    old=thin_state()._replace(unresolved_snow=False)
    out=jax.jit(step)(old)
    assert out.valid and out.land.water.snow_collapse.mask and out.state.unresolved_snow
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-4
    following=jax.jit(step)(out.state)
    assert following.valid and following.state.unresolved_snow
    assert not following.land.water.snow_collapse.mask
    assert abs(following.water_residual)<1e-8 and abs(following.energy_residual)<1e-4


def test_density_collapse_in_batch_preserves_dense_resolved_column():
    old=thin_state().land
    snow=SnowState(jnp.array([.2,1.2]),enthalpy(268.,0.,jnp.array([.2,1.2])),jnp.array([.02,.02]))
    old=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.asarray(x))),old)._replace(snow=snow)
    boundary=BOUNDARY._replace(air_temperature=268.,soil_evaporation=0.,transpiration=0.,snow_heat=0.)
    out=jax.jit(lambda s:water_cycle_step(GRID,s,HYDRAULICS,THERMAL,boundary,
        ROOTS,-150000.,-500.,1.5,.3,1800.,INTERCEPTION,AQUIFER,
        phase_change_model='clapp_hornberger',snow_fraction=.2,
        unresolved_snow_mask=jnp.array([False,False]),snow_minimum_layer_depth=.01,
        pond_freezing=True))(old)
    assert jnp.all(out.valid)
    # Both packs exceed dzmin; only density 10 collapses. Density 60 remains.
    np.testing.assert_array_equal(out.snow_collapse.mask,[True,False])
    np.testing.assert_array_equal(out.unresolved_snow_mask,[True,False])
    np.testing.assert_allclose(out.water_residual,0.,atol=1e-8)


def test_coupled_frozen_saturation_return_closes_whole_store_energy():
    old=thin_state().land
    liquid=supercooled_liquid(268.,22.5,.45,.05,120.,4.)
    ice=917.*(.45*.05-liquid/1000.)
    old=old._replace(soil=old.soil._replace(liquid=old.soil.liquid.at[0].set(liquid),
        ice=old.soil.ice.at[0].set(ice)),snow=SnowState(1.,-333700.*.8,.005))
    boundary=BOUNDARY._replace(air_temperature=268.,soil_evaporation=0.,transpiration=0.,snow_heat=0.)
    out=jax.jit(lambda s:water_cycle_step(GRID,s,HYDRAULICS,THERMAL,boundary,
        ROOTS,-150000.,-500.,1.5,.3,1800.,INTERCEPTION,AQUIFER,
        phase_change_model='clapp_hornberger',snow_fraction=.2,
        unresolved_snow_mask=False,snow_minimum_layer_depth=.01,
        saturation_excess=True,pond_freezing=True))(old)
    assert out.valid and out.snow_collapse.mask
    assert out.snow_collapse.transfer.liquid_to_soil>0.
    assert out.snow_collapse.equilibrium.excess_water>0.
    pore=out.state.soil.liquid/1000.+out.state.soil.ice/917.
    assert jnp.all(pore<=GRID.thickness*.45+1e-12)
    exported=4188.*out.aquifer.baseflow*(out.state.aquifer.temperature-273.15)
    for route in [out.surface,out.saturation_surface,out.collapse_surface,out.unresolved_surface]:
        exported+=4188.*route.runoff*(route.water_temperature-273.15)
    storage=(land_enthalpy(GRID,out.state,.45,THERMAL)-land_enthalpy(GRID,old,.45,THERMAL))/1800.
    np.testing.assert_allclose(storage+exported,0.,atol=1e-5)
    assert abs(out.water_residual)<1e-8
