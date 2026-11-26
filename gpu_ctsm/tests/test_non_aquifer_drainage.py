import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_water_cycle import GRID,HYDRAULICS,INITIAL
from gpu_ctsm.state.soil import SoilState
from gpu_ctsm.biogeophys.phase_change import supercooled_liquid
from gpu_ctsm.biogeophys.perched_drainage import PerchedDrainageParameters
from gpu_ctsm.driver.non_aquifer_drainage import (NonAquiferParameters,prepare_non_aquifer_drainage,non_aquifer_drainage_step)

P=NonAquiferParameters(4,15.,.001,2.,.02,6.,0.,.01)
PP=PerchedDrainageParameters(15.,1.,.02)


def setup():
    t=jnp.array([280.,280.,268.,278.])
    mass=jnp.array([.5,.94,.95,1.])*.45*GRID.thickness*jnp.where(t>273.15,1000.,917.)
    liquid=supercooled_liquid(t,mass,.45,GRID.thickness,120.,4.)
    state=INITIAL._replace(soil=SoilState(t,liquid,mass-liquid))
    eff=HYDRAULICS.porosity-state.soil.ice/(917.*GRID.thickness)
    prepared=prepare_non_aquifer_drainage(GRID,state.soil,HYDRAULICS,5.,4,eff)
    return state,prepared


def test_perched_then_lateral_hold_table_and_close_all_receipts():
    state,prepared=setup()
    out=jax.jit(non_aquifer_drainage_step)(GRID,state,HYDRAULICS,prepared,P,PP,1800.)
    assert out.valid and out.perched.drainage>0. and out.lateral.physical_drainage>0.
    assert out.pre_drainage.aquifer.water_table_depth==prepared.table.depth
    assert out.state.aquifer.water==state.aquifer.water
    np.testing.assert_array_equal(out.state.soil.temperature,state.soil.temperature)
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-6


def test_held_diagnosis_is_not_recomputed_after_topology_and_gradient():
    state,prepared=setup()
    state=state._replace(soil=state.soil._replace(liquid=state.soil.liquid.at[0].add(.1)))
    def run(scalar):
        return non_aquifer_drainage_step(GRID,state,HYDRAULICS,prepared,P._replace(baseflow_scalar=scalar),PP,1800.)
    out=jax.jit(run)(.001)
    assert out.valid and out.pre_drainage.aquifer.water_table_depth==prepared.table.depth
    f=lambda scalar:jnp.sum(run(scalar).state.soil.liquid*jnp.arange(1.,5.))
    eps=1e-6
    np.testing.assert_allclose(jax.jit(jax.grad(f))(.001),(f(.001+eps)-f(.001-eps))/(2*eps),rtol=1e-6,atol=1e-7)
    failed=non_aquifer_drainage_step(GRID,state,HYDRAULICS,prepared._replace(valid=False),P,PP,1800.)
    assert not failed.valid
