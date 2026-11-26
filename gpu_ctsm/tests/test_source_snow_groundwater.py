"""External source snow topology precedes groundwater withdrawal."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_source_snow_land import LAYERED,MEMORY,PARAMETERS
from test_groundwater_driver import STATE,PARAMETERS as GROUNDWATER
from test_fractional_land import SURFACES
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology
from gpu_ctsm.driver.source_snow_land import source_fractional_land_step
from gpu_ctsm.driver.finish_groundwater_land import finish_groundwater_land
from gpu_ctsm.driver.water_cycle import total_water


def advance(slope=.01):
    initial=STATE._replace(snow=LAYERED.snow)
    return source_fractional_land_step(GRID,initial,HYDRAULICS,THERMAL,
        FORCING._replace(ground_shortwave=jnp.sum(SURFACES.fraction*SURFACES.absorbed_shortwave)),
        INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,SURFACES,
        snow_memory=MEMORY,topology_parameters=PARAMETERS,
        groundwater_parameters=GROUNDWATER._replace(slope_degrees=slope))


def test_real_heat_topology_and_deferred_drainage_close_journals():
    out=jax.jit(advance)()
    assert out.valid and out.land.water.aquifer.baseflow>0.
    water=out.land.water;pre=water.pre_drainage
    assert pre is not None and water.drainage_surface is not None
    assert out.topology.combination.merges>0
    jax.tree.map(np.testing.assert_array_equal,pre.snow,water.state.snow)
    jax.tree.map(np.testing.assert_array_equal,pre.soil,water.aquifer.pre_drainage.soil)
    np.testing.assert_allclose(total_water(water.state)-total_water(pre),
        -1800.*(water.aquifer.baseflow+water.drainage_surface.runoff),atol=1e-8)
    assert abs(water.water_residual)<1e-8 and abs(out.land.energy_residual)<1e-4
    with pytest.raises(ValueError,match='exactly once'):
        finish_groundwater_land(GRID,STATE._replace(snow=LAYERED.snow),out.land,
            HYDRAULICS,THERMAL,1800.,GROUNDWATER)


def test_topology_reaction_boundary_is_independent_of_later_baseflow_slope():
    low=jax.jit(advance)(.01);high=jax.jit(advance)(1.)
    assert low.valid and high.valid
    jax.tree.map(np.testing.assert_array_equal,low.land.water.pre_drainage,high.land.water.pre_drainage)
    assert high.land.water.aquifer.baseflow>low.land.water.aquifer.baseflow
    f=jax.jit(lambda slope:jnp.sum(advance(slope).land.state.soil.liquid))
    eps=1e-5
    np.testing.assert_allclose(jax.jit(jax.grad(f))(.01),(f(.01+eps)-f(.01-eps))/(2*eps),rtol=1e-5,atol=1e-7)


def test_source_collapse_transfer_is_in_snapshot_given_to_drainage():
    from gpu_ctsm.state.hydrology import SnowLayers
    from gpu_ctsm.state.snow_optics import cold_snow_optical_memory
    from gpu_ctsm.biogeophys.phase_change import enthalpy
    mass=jnp.array([.5,0.,0.,0.,0.])
    initial=STATE._replace(snow=SnowLayers(mass,enthalpy(268.,0.,mass),jnp.array([.02,0.,0.,0.,0.])))
    memory=cold_snow_optical_memory(jnp.array([True,False,False,False,False]),54.)
    out=jax.jit(lambda:source_fractional_land_step(GRID,initial,HYDRAULICS,THERMAL,
        FORCING._replace(ground_shortwave=jnp.sum(SURFACES.fraction*SURFACES.absorbed_shortwave)),
        INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,60.,INTERCEPTION,AQUIFER,SURFACES,
        snow_memory=memory,topology_parameters=PARAMETERS,groundwater_parameters=GROUNDWATER))()
    assert out.valid and out.topology.removal.collapsed
    pre=out.land.water.pre_drainage
    jax.tree.map(np.testing.assert_array_equal,pre.soil,out.thermal_transfer.state.soil)
    assert out.land.water.aquifer.baseflow>0.
    assert abs(out.land.energy_residual)<1e-4
