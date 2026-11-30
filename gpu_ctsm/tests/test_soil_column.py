import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

from gpu_ctsm.biogeophys.soil_grid import grid_from_interfaces
from gpu_ctsm.biogeophys.soil_hydraulics import SoilHydraulics,root_profile,root_uptake
from gpu_ctsm.biogeophys.soil_thermal import SoilThermalParameters
from gpu_ctsm.driver.soil_column import (
    SoilBoundary,explicit_soil_state,soil_column_step,soil_surface_conditions)

GRID=grid_from_interfaces([0.,.05,.2,.5,1.])
PARAMS=SoilHydraulics(jnp.full(4,.45),jnp.full(4,.002),jnp.full(4,120.),jnp.full(4,4.))
THERMAL=SoilThermalParameters(2e6,2.,.25)
ROOTS=root_profile(GRID.interfaces,7.,1.)
INITIAL=explicit_soil_state(GRID,PARAMS.porosity,jnp.array([300.,299.,298.,298.]),.65)
BOUNDARY=SoilBoundary(.0001,.00001,.00002,30.,0.,298.,298.)
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/soil_reference.json').read_text())


def advance(state=INITIAL,params=PARAMS,boundary=BOUNDARY):
    return soil_column_step(GRID,state,params,THERMAL,boundary,ROOTS,-150000.,-500.,1800.)


def test_coupled_column_water_heat_and_hydraulic_gradient():
    out=jax.jit(advance)()
    assert out.valid
    assert abs(out.water.water_residual)<1e-8
    assert abs(out.energy_residual)<1e-5
    assert np.all(out.state.liquid>0.)
    loss=lambda k:advance(params=PARAMS._replace(saturated_conductivity=jnp.full(4,k))).state.temperature[0]
    gradient=jax.jit(jax.grad(loss))(.002)
    eps=1e-6
    fd=(loss(.002+eps)-loss(.002-eps))/(2*eps)
    np.testing.assert_allclose(gradient,fd,rtol=2e-5,atol=1e-7)


def test_conservative_water_enthalpy_and_sequential_day_night():
    cool=advance(boundary=BOUNDARY._replace(infiltration=.001,evaporation=0.,transpiration=0.,surface_heat=0.,infiltration_temperature=280.))
    assert cool.valid
    assert cool.state.temperature[0]<INITIAL.temperature[0]
    assert abs(cool.energy_residual)<1e-5
    def one(state,index):
        boundary=BOUNDARY._replace(surface_heat=30.*jnp.sin(2.*jnp.pi*index/48.))
        out=advance(state,boundary=boundary)
        return out.state,out
    final,series=jax.jit(lambda state:jax.lax.scan(one,state,jnp.arange(48)))(INITIAL)
    assert np.all(series.valid)
    np.testing.assert_allclose(series.energy_residual,0.,atol=1e-5)
    np.testing.assert_allclose(series.water.water_residual,0.,atol=1e-8)
    assert np.all(np.isfinite(final.temperature))


def test_unsupported_phase_and_unmet_demand_are_invalid():
    frozen=INITIAL._replace(temperature=INITIAL.temperature.at[0].set(270.))
    assert not advance(frozen).valid
    icy=INITIAL._replace(ice=jnp.ones(4)*.01)
    assert not advance(icy).valid
    dry=explicit_soil_state(GRID,PARAMS.porosity,298.,.03)
    failed=advance(dry)
    assert not failed.valid
    assert failed.roots.unmet_demand>0.


def test_source_kelvin_surface_and_root_stress():
    state=INITIAL._replace(liquid=jnp.array([12.,42.,84.,140.]))
    for air,q,hr in REFERENCE['surface']:
        out=soil_surface_conditions(GRID,state,PARAMS,101325.,air)
        assert out.valid
        np.testing.assert_allclose(out.specific_humidity,q,rtol=1e-13)
        np.testing.assert_allclose(out.relative_humidity,hr,rtol=1e-13)
    result=root_uptake(jnp.array([-100.,-1000.,-100000.,-200000.]),jnp.full(4,298.),
        jnp.full(4,.1),PARAMS.porosity,ROOTS,.00002,-150000.,-500.,
        effective_porosity=jnp.array([.45,.36,.225,.45]))
    assert result.valid
    np.testing.assert_allclose(jnp.concatenate((jnp.atleast_1d(result.stress),result.fractions)),REFERENCE['root_stress'],rtol=1e-13)


def test_single_layer_and_batched_columns():
    grid=grid_from_interfaces([0.,.5])
    params=SoilHydraulics(jnp.array([.45]),jnp.array([.002]),jnp.array([120.]),jnp.array([4.]))
    state=explicit_soil_state(grid,params.porosity,298.,.6)
    result=soil_column_step(grid,state,params,THERMAL,BOUNDARY,jnp.ones(1),-150000.,-500.,300.)
    assert result.valid
    batch=INITIAL._replace(temperature=jnp.stack((INITIAL.temperature,INITIAL.temperature+1.)),
        liquid=jnp.stack((INITIAL.liquid,INITIAL.liquid)),ice=jnp.zeros((2,4)))
    result=jax.jit(advance)(batch)
    assert np.all(result.valid)
    assert result.state.temperature.shape==(2,4)


def test_source_ordered_column_closes_water_and_enthalpy_without_cold_melt():
    cold = INITIAL._replace(temperature=jnp.full(4, 272.),
                            ice=INITIAL.liquid, liquid=jnp.zeros(4))
    boundary = SoilBoundary(0., 0., 0., 0., 0., 298., 298.)
    out = jax.jit(lambda state: soil_column_step(
        GRID, state, PARAMS, THERMAL, boundary, ROOTS, -150000., -500., 1800.,
        phase_change_model="source_ordered"))(cold)
    assert out.valid
    np.testing.assert_array_equal(out.state.ice, cold.ice)
    np.testing.assert_array_equal(out.state.liquid, cold.liquid)
    np.testing.assert_allclose(out.state.temperature, cold.temperature, atol=1e-12)
