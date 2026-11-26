import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.soil_water import water_fluxes,richards_step
from gpu_ctsm.biogeophys.soil_grid import grid_from_interfaces
from gpu_ctsm.biogeophys.soil_hydraulics import SoilHydraulics
from gpu_ctsm.biogeophys.phase_change import enthalpy
from gpu_ctsm.biogeophys.snow_layers import compact_snow,remap_snow,layered_snow_step,SnowCompactionParameters,anderson_compaction
from gpu_ctsm.state.hydrology import SnowLayers

GRID=grid_from_interfaces([0.,.05,.2,.5,1.])
P=SoilHydraulics(jnp.full(4,.45),jnp.full(4,.002),jnp.full(4,120.),jnp.full(4,4.))
COMPACTION=SnowCompactionParameters(9e5,100.)


def test_compiled_fortran_anderson_compaction():
    reference=json.loads((Path(__file__).parents[1]/'fixtures/hydrology_reference.json').read_text())
    i=jnp.arange(1.,4.)
    rate=jax.jit(anderson_compaction)(5.*(i-1.),5.*i,2.*i,100.*i,9e5)
    np.testing.assert_allclose(rate,reference['anderson_compaction'],rtol=1e-13)


def test_aquifer_boundary_hydrostatic_zero_upward_and_downward_flow():
    depth=1.5
    suction=120.+1000.*(depth-GRID.centers)
    water=1000.*GRID.thickness*.45*(suction/120.)**(-.25)
    q=water_fluxes(water,GRID,P,0.,bottom='aquifer',water_table_depth=depth)
    np.testing.assert_allclose(q,0.,atol=1e-17)
    assert water_fluxes(water*.8,GRID,P,0.,bottom='aquifer',water_table_depth=depth)[-1]<0.
    assert water_fluxes(water*1.1,GRID,P,0.,bottom='aquifer',water_table_depth=depth)[-1]>0.
    solve=lambda w:richards_step(GRID,w,P,0.,0.,jnp.zeros(4),1800.,bottom='aquifer',water_table_depth=depth)
    out=jax.jit(solve)(water*.8)
    assert out.valid and out.interface_flux[-1]<0.
    np.testing.assert_allclose(jnp.sum(out.liquid-water*.8),-1800.*out.interface_flux[-1],atol=1e-9)
    scalar=lambda z:water_fluxes(water*.8,GRID,P,0.,bottom='aquifer',water_table_depth=z)[-1]
    grad=jax.grad(scalar)(depth);eps=1e-5
    np.testing.assert_allclose(grad,(scalar(depth+eps)-scalar(depth-eps))/(2*eps),rtol=1e-6,atol=1e-12)
    assert not richards_step(GRID,water,P,0.,0.,jnp.zeros(4),1800.,bottom='aquifer',water_table_depth=.9).valid


def test_snow_split_merge_compaction_preserve_water_and_heat():
    water=jnp.array([20.,10.,0.,0.]);t=jnp.array([265.,270.,273.15,273.15])
    state=SnowLayers(water,enthalpy(t,0.,water),jnp.array([.2,.1,0.,0.]))
    fine,valid=jax.jit(remap_snow)(state,.04)
    assert valid and np.sum(fine.water>0.)==4
    np.testing.assert_allclose(jnp.sum(fine.water),30.)
    np.testing.assert_allclose(jnp.sum(fine.enthalpy),jnp.sum(state.enthalpy),atol=1e-7)
    coarse,valid=remap_snow(fine,1.)
    assert valid and np.sum(coarse.water>0.)==1
    np.testing.assert_allclose(jnp.sum(coarse.water),30.)
    np.testing.assert_allclose(jnp.sum(coarse.enthalpy),jnp.sum(state.enthalpy),atol=1e-7)
    compact,valid=compact_snow(fine,1800.,COMPACTION)
    assert valid and jnp.sum(compact.depth)<jnp.sum(fine.depth)
    np.testing.assert_array_equal(compact.water,fine.water)
    np.testing.assert_array_equal(compact.enthalpy,fine.enthalpy)
    assert np.all(compact.depth>=compact.water/917.)


def test_layered_snow_conduction_sublimation_melt_and_refreeze():
    water=jnp.array([5.,10.,15.,0.])
    state=SnowLayers(water,enthalpy(jnp.array([268.,270.,272.,273.15]),0.,water),jnp.array([.05,.1,.15,0.]))
    solve=jax.jit(lambda s,heat:layered_snow_step(s,0.,0.,268.,270.,heat,1800.,sublimation=1e-5,
        vapor_temperature=268.,compaction=COMPACTION))
    cold=solve(state,-20.)
    assert cold.valid
    np.testing.assert_allclose(jnp.sum(cold.state.water),29.982,atol=1e-10)
    assert abs(cold.energy_residual)<1e-4
    warm=solve(state,800.)
    assert warm.valid and warm.drainage>0.
    assert abs(warm.water_residual)<1e-9 and abs(warm.energy_residual)<1e-4
    rain=layered_snow_step(state,.001,0.,275.,270.,0.,1800.)
    assert rain.valid and rain.ice>jnp.sum(water)
    assert abs(rain.energy_residual)<1e-4
    empty=SnowLayers(jnp.zeros(4),jnp.zeros(4),jnp.zeros(4))
    bypass=layered_snow_step(empty,.001,0.,280.,275.,30.,1800.)
    assert bypass.valid
    np.testing.assert_allclose(bypass.drainage,.001)
    np.testing.assert_allclose(bypass.ground_heat,30.)
    frost=layered_snow_step(empty,0.,0.,268.,270.,0.,1800.,sublimation=-1e-5,vapor_temperature=268.)
    assert frost.valid and jnp.sum(frost.state.water)>0.
    assert not layered_snow_step(empty,0.,0.,268.,270.,0.,1800.,sublimation=.001,vapor_temperature=268.).valid
    loss=lambda heat:solve(state,heat).temperature
    grad=jax.grad(loss)(-20.);eps=.01
    np.testing.assert_allclose(grad,(loss(-20.+eps)-loss(-20.-eps))/(2*eps),rtol=2e-5,atol=1e-8)
