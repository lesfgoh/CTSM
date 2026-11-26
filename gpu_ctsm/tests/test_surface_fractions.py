import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.surface_fractions import surface_fractions
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/surface_fractions_reference.json').read_text())
CASES=[(2.,0.,0.),(0.,0.,0.),(1e-9,0.,0.),(100.,20.,.8),(.01,20.,1.),(20.,20.,.2),(1e-7,0.,0.)]

@pytest.mark.parametrize('index',range(7))
def test_source_newton_and_overlap(index):
    water,snow,fraction=CASES[index]
    out=jax.jit(lambda w:surface_fractions(w,.05,snow,fraction,fraction,1800.,iterations=10))(water)
    np.testing.assert_allclose([out.pond,out.pond_without_snow,out.snow_albedo,out.snow_flux,out.tiny_pond_to_soil],
        REFERENCE['cases'][index],rtol=2e-8,atol=2e-14)
    if index in (0,1,2,3,5):assert out.valid
    if index==6:assert not out.valid  # ten source iterations leave unresolved storage


def test_converged_small_pond_gradient_and_batched_area_partition():
    water=jnp.array([0.,1e-9,1e-7,.01,2.,100.])
    out=jax.jit(surface_fractions)(water,.05,20.,.8,.8,1800.)
    assert np.all(out.valid)
    np.testing.assert_allclose(out.pond+out.snow_flux+out.bare_flux,1.,atol=1e-14)
    np.testing.assert_allclose(out.storage_residual,0.,atol=1e-10)
    assert out.tiny_pond_to_soil[1]>0. and out.pond[1]==0.
    f=lambda w:surface_fractions(w,.05,20.,.8,.8,1800.).pond
    eps=1e-4
    np.testing.assert_allclose(jax.jit(jax.grad(f))(100.),(f(100.+eps)-f(100.-eps))/(2*eps),rtol=1e-7)
    assert not surface_fractions(-1.,.05,0.,0.,0.,1800.).valid
    assert not surface_fractions(1.,0.,0.,0.,0.,1800.).valid


def test_tiny_pond_transfer_retains_water_heat_and_gradients():
    from gpu_ctsm.biogeophys.surface_fractions import transfer_tiny_pond
    from gpu_ctsm.state.hydrology import SurfaceWater
    from gpu_ctsm.state.soil import SoilState
    soil=SoilState(jnp.array([280.,285.]),jnp.array([10.,20.]),jnp.zeros(2))
    def run(temp):
        pond=SurfaceWater(jnp.array(5e-9),4188.*5e-9*(temp-273.15))
        fractions=surface_fractions(pond.water,.05,0.,0.,0.,1800.)
        return transfer_tiny_pond(pond,soil,fractions.tiny_pond_to_soil,1800.,55000.)
    out=jax.jit(run)(300.)
    assert out.valid and out.surface.water==0. and out.surface.enthalpy==0.
    np.testing.assert_allclose(out.soil.liquid,[10.+5e-9,20.],atol=1e-14)
    assert abs(out.water_residual)<1e-10 and abs(out.energy_residual)<1e-6
    np.testing.assert_allclose(jax.grad(lambda t:run(t).enthalpy)(300.),4188.*5e-9,rtol=1e-14)
    batch=jax.jit(run)(jnp.array([290.,300.]))
    assert np.all(batch.valid) and batch.soil.temperature.shape==(2,2)
    assert not transfer_tiny_pond(SurfaceWater(1.,0.),soil,.001,1800.,55000.).valid
