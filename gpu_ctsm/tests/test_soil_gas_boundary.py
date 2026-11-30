"""Real groundwater endpoints produce distinct soil/gas physical boundaries."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_groundwater_driver import advance,STATE
from test_water_cycle import GRID,HYDRAULICS
from test_soil_methane import setup,run
from gpu_ctsm.driver.soil_gas_boundary import (
    pre_drainage_reaction_boundary, soil_gas_physical_boundary,
)
from gpu_ctsm.driver.water_storage_boundary import physical_water_storage


def boundary(water):
    c,rf,sp,grid,drain,gf,gp,stores=setup()
    return soil_gas_physical_boundary(water,GRID,HYDRAULICS,rf,gf,
        ground_temperature=water.state.soil.temperature[0])


def test_actual_pre_and_post_drainage_replaces_caller_diagnostics():
    water=jax.jit(advance)();out=jax.jit(boundary)(water)
    assert out.valid and water.aquifer.baseflow>0.
    _, template, _, _, _, gas, _, _ = setup()
    forcing, grid, suction, valid = pre_drainage_reaction_boundary(
        water.pre_drainage, GRID, HYDRAULICS, template, gas.soil.temperature.size)
    assert valid
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=2e-15, atol=0.),
                 forcing, out.reaction_forcing)
    jax.tree.map(np.testing.assert_array_equal, grid, out.organic_grid)
    np.testing.assert_array_equal(suction, out.gas_forcing.soil.suction[:suction.size])
    np.testing.assert_array_equal(out.reaction_forcing.soil.liquid,water.pre_drainage.soil.liquid[:3])
    np.testing.assert_array_equal(out.gas_forcing.soil.liquid,water.state.soil.liquid[:3])
    assert jnp.any(out.reaction_forcing.soil.liquid!=out.gas_forcing.soil.liquid)
    np.testing.assert_array_equal(out.drainage.liquid,water.state.soil.liquid)
    assert out.drainage.drainage==water.aquifer.baseflow
    np.testing.assert_array_equal(out.gas_forcing.production.temperature,out.gas_forcing.soil.temperature)


def coupled(water):
    c,rf,sp,grid,drain,gf,gp,stores=setup()
    b=boundary(water)
    batched=jax.tree.map(lambda x:jnp.atleast_1d(x)[None,...] if jnp.ndim(x)>0 else jnp.atleast_1d(x),water.state)
    stores=physical_water_storage(batched,plant_water=jnp.array([0.]),excess_ice=jnp.zeros((1,4)),
        aquifer_baseline=jnp.array([500.]),hydrologically_active=jnp.array([True]),unresolved_snow=jnp.array([False]))
    return run(c,b.reaction_forcing,sp,b.organic_grid,b.drainage,b.gas_forcing,gp,stores.stores)


def test_real_physical_proposal_drives_connected_soil_and_gas():
    out=jax.jit(coupled)(advance())
    assert out.committed
    assert abs(out.carbon_residual)<1e-8 and abs(out.nitrogen_residual)<1e-8


def test_temperature_gradient_through_physics_soil_and_gas():
    def response(delta):
        state=STATE._replace(soil=STATE.soil._replace(temperature=STATE.soil.temperature+delta))
        out=coupled(advance(state))
        return jnp.sum(out.checkpoint.soil.pools.carbon)+1e4*jnp.sum(out.checkpoint.gas.gas.column.unsaturated.methane)
    f=jax.jit(response);epsilon=1e-3
    ad=jax.jit(jax.grad(response))(0.)
    assert jnp.isfinite(ad) and ad!=0.
    np.testing.assert_allclose(ad,(f(epsilon)-f(-epsilon))/(2*epsilon),rtol=2e-5,atol=1e-7)


def test_perched_and_numerical_water_are_not_surface_leaching_flux():
    water=advance();base=boundary(water)
    # These other exports have their own source receipts, not qflx_surf.
    changed=boundary(water._replace(runoff=water.runoff+100.))
    np.testing.assert_array_equal(changed.surface_runoff,base.surface_runoff)
    failed=boundary(water._replace(valid=False))
    assert not failed.valid
    with pytest.raises(ValueError,match='snapshots'):
        boundary(water._replace(pre_drainage=None))


def test_physical_snow_prefix_maps_to_native_bottom_allocated_gas_slots():
    from gpu_ctsm.state.hydrology import SnowLayers
    snow=SnowLayers(jnp.array([6.,3.,0.,0.]),jnp.array([-333700.*6.,-333700.*3.,0.,0.]),jnp.array([.06,.03,0.,0.]))
    water=advance();water=water._replace(state=water.state._replace(snow=snow))
    out=boundary(water)
    assert out.valid
    np.testing.assert_array_equal(out.gas_forcing.snow.active,[False,False,True,True])
    np.testing.assert_allclose(out.gas_forcing.snow.ice,[0.,0.,6.,3.])
    np.testing.assert_allclose(out.gas_forcing.snow.thickness,[0.,0.,.06,.03])
