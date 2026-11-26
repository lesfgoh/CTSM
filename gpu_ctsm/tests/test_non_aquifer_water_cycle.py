import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER,BOUNDARY
from test_groundwater_driver import STATE
from test_non_aquifer_drainage import P,PP
from gpu_ctsm.driver.water_cycle import water_cycle_step,total_water
from gpu_ctsm.driver.land import land_step
from test_land import INPUT,FORCING,TRANSFER,physiology


def advance(scalar=.001):
    return water_cycle_step(GRID,STATE,HYDRAULICS,THERMAL,BOUNDARY,ROOTS,-150000.,-500.,
        1.5,.3,1800.,INTERCEPTION,AQUIFER,non_aquifer_parameters=P._replace(baseflow_scalar=scalar),perched_parameters=PP)


def test_actual_vertical_flow_then_local_topology_and_non_aquifer_drainage():
    out=jax.jit(advance)()
    assert out.valid and out.non_aquifer.valid and out.aquifer.baseflow>0.
    assert out.soil.water.interface_flux[-1]==0.
    assert out.state.aquifer.water==STATE.aquifer.water
    assert out.pre_drainage is not None
    assert abs(out.water_residual)<1e-8
    np.testing.assert_allclose(total_water(out.state)-total_water(out.pre_drainage),
        -1800.*(out.aquifer.baseflow+out.perched.drainage+out.ice_runoff),atol=1e-8)


def test_full_land_energy_budget_with_explicit_source_energy():
    out=jax.jit(lambda:land_step(GRID,STATE,HYDRAULICS,THERMAL,FORCING,
        INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
        non_aquifer_parameters=P,perched_parameters=PP,phase_change_model=None))()
    assert out.valid and abs(out.energy_residual)<1e-4
    assert abs(out.water.water_residual)<1e-8


def test_lateral_parameter_gradient_through_actual_water_driver():
    f=lambda scalar:jnp.sum(advance(scalar).state.soil.liquid*jnp.arange(1.,5.))
    eps=1e-6
    np.testing.assert_allclose(jax.jit(jax.grad(f))(.001),(f(.001+eps)-f(.001-eps))/(2*eps),rtol=1e-6,atol=1e-7)


def test_fractional_land_energy_uses_non_aquifer_export_receipts():
    from gpu_ctsm.driver.fractional_land import fractional_land_step
    from test_fractional_land import STATE as FRACTIONAL,SURFACES
    state=STATE._replace(snow=FRACTIONAL.snow,surface=FRACTIONAL.surface)
    out=jax.jit(lambda:fractional_land_step(GRID,state,HYDRAULICS,THERMAL,
        FORCING._replace(ground_shortwave=jnp.sum(SURFACES.fraction*SURFACES.absorbed_shortwave)),
        INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,SURFACES,
        non_aquifer_parameters=P,perched_parameters=PP,phase_change_model=None))()
    assert out.valid and out.water.non_aquifer.valid
    assert abs(out.energy_residual)<1e-4 and abs(out.water.water_residual)<1e-8
