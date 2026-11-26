"""Source WaterTable / Drainage boundary retains the un-drained proposal."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_groundwater_driver import advance,STATE,PARAMETERS
from test_water_cycle import GRID,HYDRAULICS,THERMAL
from gpu_ctsm.biogeophys.soil_thermal import thermal_properties
from gpu_ctsm.driver.groundwater import groundwater_drainage


def test_real_water_driver_retains_recharge_before_baseflow():
    out=jax.jit(advance)()
    pre=out.aquifer.pre_drainage
    assert out.valid and pre.valid
    jax.tree.map(np.testing.assert_array_equal,pre.soil,out.soil.state)
    assert jnp.sum(pre.soil.liquid)>jnp.sum(out.aquifer.soil.liquid)
    assert out.aquifer.baseflow>0.
    props=thermal_properties(GRID,pre.soil.temperature,pre.soil.liquid,pre.soil.ice,HYDRAULICS.porosity,THERMAL)
    dry=props.heat_capacity-4188.*pre.soil.liquid-2117.27*pre.soil.ice
    replay=jax.jit(groundwater_drainage)(GRID,pre,HYDRAULICS,dry,1800.,PARAMETERS)
    # Separate compilation changes fusion/roundoff in the energy receipt.
    jax.tree.map(lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12),replay.soil,out.aquifer.soil)
    jax.tree.map(lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12),replay.state,out.aquifer.state)
    assert replay.valid
    np.testing.assert_allclose(replay.water_residual,out.aquifer.water_residual,atol=1e-10)
    np.testing.assert_allclose(replay.energy_residual,out.aquifer.energy_residual,atol=1e-7)


def test_reaction_boundary_has_no_slope_baseflow_dependency():
    # Slope affects Drainage, not the preceding source WaterTable operation.
    low=advance(slope=.01);high=advance(slope=1.)
    jax.tree.map(np.testing.assert_array_equal,low.aquifer.pre_drainage,high.aquifer.pre_drainage)
    assert high.aquifer.baseflow>low.aquifer.baseflow
    f=lambda slope:jnp.sum(advance(slope=slope).aquifer.soil.liquid)
    eps=1e-5
    np.testing.assert_allclose(jax.grad(f)(.01),(f(.01+eps)-f(.01-eps))/(2*eps),rtol=1e-5,atol=1e-7)


def test_failed_recharge_cannot_be_accepted_by_drainage():
    out=advance();pre=out.aquifer.pre_drainage
    props=thermal_properties(GRID,pre.soil.temperature,pre.soil.liquid,pre.soil.ice,HYDRAULICS.porosity,THERMAL)
    dry=props.heat_capacity-4188.*pre.soil.liquid-2117.27*pre.soil.ice
    failed=groundwater_drainage(GRID,pre._replace(valid=False),HYDRAULICS,dry,1800.,PARAMETERS)
    assert not failed.valid


def test_local_snow_collapse_is_in_reaction_snapshot_before_drainage():
    from test_unresolved_exchange import thin_state
    from test_water_cycle import ROOTS,INTERCEPTION,AQUIFER,BOUNDARY
    from gpu_ctsm.driver.water_cycle import water_cycle_step,total_water
    old=thin_state().land
    boundary=BOUNDARY._replace(air_temperature=268.,soil_evaporation=0.,transpiration=0.,snow_heat=0.)
    out=jax.jit(lambda s:water_cycle_step(GRID,s,HYDRAULICS,THERMAL,boundary,
        ROOTS,-150000.,-500.,1.5,.3,1800.,INTERCEPTION,AQUIFER,
        phase_change_model='clapp_hornberger',snow_fraction=.2,
        unresolved_snow_mask=False,snow_minimum_layer_depth=.01,pond_freezing=True,
        groundwater_parameters=PARAMETERS))(old)
    assert out.valid and out.snow_collapse.mask
    pre=out.pre_drainage
    assert pre is not None and out.drainage_surface is not None
    jax.tree.map(np.testing.assert_array_equal,pre.soil,out.aquifer.pre_drainage.soil)
    assert jnp.any(pre.soil.liquid!=out.soil.state.liquid)
    # Drainage exports are absent from this earlier state, but close against
    # the complete post-drainage endpoint including its surface excess.
    np.testing.assert_allclose(total_water(out.state)-total_water(pre),
        -1800.*(out.aquifer.baseflow+out.drainage_surface.runoff),atol=1e-8)
