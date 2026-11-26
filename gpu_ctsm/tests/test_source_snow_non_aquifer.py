import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_source_snow_land import LAYERED,MEMORY,PARAMETERS
from test_groundwater_driver import STATE
from test_non_aquifer_drainage import P,PP
from test_fractional_land import SURFACES
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology
from gpu_ctsm.driver.source_snow_land import source_fractional_land_step
from gpu_ctsm.driver.finish_non_aquifer_land import finish_non_aquifer_land
from gpu_ctsm.driver.water_cycle import total_water


def advance(scalar=.001,*,tiny=False):
    initial=STATE._replace(snow=LAYERED.snow);memory=MEMORY
    if tiny:
        from gpu_ctsm.state.hydrology import SnowLayers
        from gpu_ctsm.state.snow_optics import cold_snow_optical_memory
        from gpu_ctsm.biogeophys.phase_change import enthalpy
        mass=jnp.array([.5,0.,0.,0.,0.])
        initial=initial._replace(snow=SnowLayers(mass,enthalpy(268.,0.,mass),jnp.array([.02,0.,0.,0.,0.])))
        memory=cold_snow_optical_memory(jnp.array([True,False,False,False,False]),54.)
    return source_fractional_land_step(GRID,initial,HYDRAULICS,THERMAL,
        FORCING._replace(ground_shortwave=jnp.sum(SURFACES.fraction*SURFACES.absorbed_shortwave)),
        INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,60. if tiny else 1800.,INTERCEPTION,AQUIFER,SURFACES,
        snow_memory=memory,topology_parameters=PARAMETERS,
        non_aquifer_parameters=P._replace(baseflow_scalar=scalar),perched_parameters=PP)


def test_source_topology_then_non_aquifer_drainage_and_atomic_soil_gas_record():
    out=jax.jit(advance)();water=out.land.water
    assert out.valid and water.non_aquifer.valid and water.aquifer.baseflow>0.
    assert out.topology.combination.merges>0
    np.testing.assert_allclose(total_water(water.state)-total_water(water.pre_drainage),
        -1800.*(water.aquifer.baseflow+water.perched.drainage+water.ice_runoff),atol=1e-8)
    assert abs(out.land.energy_residual)<1e-4
    with pytest.raises(ValueError,match='exactly once'):
        finish_non_aquifer_land(GRID,STATE,out.land,HYDRAULICS,THERMAL,1800.,P,PP)
    from test_physical_biogeochemical_record import inputs,run
    old,record,held,_=inputs()
    old=old._replace(day=old.day._replace(land=old.day.land._replace(land=STATE._replace(snow=LAYERED.snow))))
    record=record._replace(interval=record.interval._replace(state=record.interval.state._replace(land=water.state)))
    held=held._replace(water_stores=held.water_stores._replace(aquifer_baseline=jnp.atleast_1d(water.state.aquifer.water)))
    accepted=jax.jit(run)(old,record,held,water)
    assert accepted.committed and accepted.checkpoint.day.clock.step==1


def test_later_flow_parameter_does_not_change_reaction_snapshot_and_ad():
    low=jax.jit(advance)(.001);high=jax.jit(advance)(.002)
    assert low.valid and high.valid
    jax.tree.map(np.testing.assert_array_equal,low.land.water.pre_drainage,high.land.water.pre_drainage)
    f=jax.jit(lambda scalar:jnp.sum(advance(scalar).land.state.soil.liquid*jnp.arange(1.,5.)))
    eps=1e-6
    np.testing.assert_allclose(jax.jit(jax.grad(f))(.001),(f(.001+eps)-f(.001-eps))/(2*eps),rtol=1e-5,atol=1e-7)


def test_source_collapse_transfer_is_in_actual_drainage_input():
    out=jax.jit(lambda:advance(tiny=True))()
    assert out.valid and out.topology.removal.collapsed
    jax.tree.map(np.testing.assert_array_equal,out.land.water.pre_drainage.soil,out.thermal_transfer.state.soil)
    assert abs(out.land.water.water_residual)<1e-8 and abs(out.land.energy_residual)<1e-4
