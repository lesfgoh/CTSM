import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.saturated_baseflow import saturated_baseflow,topographic_baseflow
from gpu_ctsm.biogeophys.saturation import redistribute_saturation
from gpu_ctsm.state.soil import SoilState
from gpu_ctsm.state.hydrology import AquiferState
from test_recharge import PARAMS
from test_soil_column import GRID

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/baseflow_reference.json').read_text())
SOIL=SoilState(jnp.array([280.,285.,290.,295.]),jnp.array([20.,55.,100.,240.]),jnp.zeros(4))
DRY=2e6*(1.-PARAMS.porosity)*GRID.thickness


def run(depth=.4,rate=.001,water=500.,soil=SOIL):
    return saturated_baseflow(GRID,soil,AquiferState(water,depth,300.),PARAMS,
        rate,1800.,.02,500.,DRY)


@pytest.mark.parametrize('case,depth,rate,water',[
    (0,.4,.001,500.),(1,.4,.1,500.),(2,3.,.001,500.),
    (3,3.,.001,550.),(4,1.,.001,500.),(5,.4,0.,500.)])
def test_fortran_mass_table_parity_and_heat(case,depth,rate,water):
    out=jax.jit(run)(depth,rate,water)
    assert out.valid
    np.testing.assert_allclose(jnp.concatenate((out.soil.liquid,
        jnp.array([out.aquifer.water,out.aquifer.water_table_depth]))),
        REFERENCE['cases'][case],atol=1e-12,rtol=1e-13)
    assert abs(out.water_residual)<1e-9 and abs(out.energy_residual)<1e-6
    np.testing.assert_allclose(out.enthalpy_flux,
        4188.*(jnp.sum(out.layer_removal*(SOIL.temperature-273.15))
               +out.aquifer_removal*(300.-273.15))/1800.,rtol=1e-13,atol=1e-12)
    if case==1:
        assert out.aquifer_removal>0. and out.aquifer.water_table_depth>1.
    if case==3:
        assert out.requires_redistribution and out.aquifer_to_soil>0.
        assert out.soil.temperature[-1]>SOIL.temperature[-1]
        energy=(DRY+4188.*out.soil.liquid)*(out.soil.temperature-273.15)
        routed=redistribute_saturation(out.soil.liquid,0.,energy,
            PARAMS.porosity*GRID.thickness*1000.,DRY)
        assert routed.valid
        initial_heat=jnp.sum((DRY+4188.*SOIL.liquid)*(SOIL.temperature-273.15))+4188.*water*(300.-273.15)
        final_heat=jnp.sum(routed.enthalpy)+4188.*out.aquifer.water*(300.-273.15)
        np.testing.assert_allclose(final_heat-initial_heat+1800.*out.enthalpy_flux+routed.surface_enthalpy,0.,atol=1e-6)


def test_gradients_batch_and_unfunded_removal():
    batched=jax.jit(run)(jnp.array([.4,3.]),jnp.array([.1,.001]),500.)
    assert np.all(batched.valid)
    for field in ('enthalpy_flux','energy_residual'):
        assert np.all(np.isfinite(getattr(batched,field)))
    f=lambda rate:run(rate=rate).aquifer.water_table_depth
    eps=1e-7
    np.testing.assert_allclose(jax.jit(jax.grad(f))(.1),(f(.1+eps)-f(.1-eps))/(2*eps),rtol=1e-7)
    assert not run(rate=.1,water=0.).valid
    dry=SOIL._replace(liquid=SOIL.liquid.at[2].set(0.))
    assert not run(soil=dry).valid
    assert not run(rate=-.01).valid
    assert not run(depth=79.,rate=1.).valid


def test_topographic_rate_layer_range_ice_and_gradient():
    ice=jnp.array([.1,.2,.3,.4])
    rate,valid=jax.jit(topographic_baseflow)(GRID,.4,ice,10.,1.5,6.)
    assert valid
    # jwt=2 in Fortran: averaging begins in layer 2, above containing layer 3.
    mean=np.sum(np.asarray(ice[1:])*np.asarray(GRID.thickness[1:]))/np.sum(GRID.thickness[1:])
    expected=10.**(-6.*mean)*10.*np.sin(np.pi/18.)*np.exp(-.4/1.5)
    np.testing.assert_allclose(rate,expected,rtol=1e-14)
    f=lambda slope:topographic_baseflow(GRID,.4,ice,slope,1.5,6.)[0]
    eps=1e-4
    np.testing.assert_allclose(jax.grad(f)(10.),(f(10.+eps)-f(10.-eps))/(2*eps),rtol=1e-8)
    assert not topographic_baseflow(GRID,.4,ice,10.,0.,6.)[1]


def test_frozen_layer_fixed_ice_enthalpy_and_zero_flow_identity():
    soil=SOIL._replace(temperature=SOIL.temperature.at[2].set(272.),
                       ice=jnp.array([0.,0.,3.,0.]))
    out=jax.jit(lambda rate:run(rate=rate,soil=soil))(.001)
    assert out.valid
    np.testing.assert_array_equal(out.soil.ice,soil.ice)
    np.testing.assert_allclose(out.soil.temperature,soil.temperature,atol=1e-12)
    assert out.enthalpy_flux<0.  # supercooled liquid removes negative sensible heat
    assert abs(out.energy_residual)<1e-6
    stopped=run(rate=0.,soil=soil)
    assert stopped.valid
    np.testing.assert_array_equal(stopped.soil.liquid,soil.liquid)
    np.testing.assert_allclose(stopped.soil.temperature,soil.temperature,atol=1e-12)
