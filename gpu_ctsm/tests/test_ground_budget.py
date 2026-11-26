import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.radiation.ground_budget import ground_shortwave_budget

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/ground_budget_reference.json').read_text())


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_compiled_source_distinct_optical_and_thermal_journals(case):
    soil,snow,optical,thermal,errsol,errseb,gap,exchange=case['expected']
    pond=.1*(1.-case['current_fraction'])
    fraction=jnp.array([1.-case['current_fraction']-pond,case['current_fraction'],pond])
    absorbed=jnp.array([soil,snow,soil])
    source=jax.jit(lambda a,f:ground_shortwave_budget(a,f,optical,policy='source',
        cached_snow_fraction=case['cached_fraction']))(absorbed,fraction)
    assert source.valid
    np.testing.assert_allclose([source.thermal_absorbed,source.optical_absorbed,
        source.optical_difference,source.area_exchange],[thermal,optical,gap,exchange],rtol=1e-13,atol=1e-12)
    np.testing.assert_allclose([source.residual,source.reconstruction_residual,errsol,errseb],0.,atol=1e-12)
    strict=ground_shortwave_budget(absorbed,fraction,optical)
    assert bool(strict.valid)==(abs(gap)<1e-6)


def test_source_budget_gradients_batching_and_wrong_optical_mean():
    soil=179.5;snow=77.;old=.2;current=.6
    def response(f):
        return ground_shortwave_budget(jnp.array([soil,snow,soil]),jnp.array([.9-f,f,.1]),
            (1.-old)*soil+old*snow,policy='source',cached_snow_fraction=old)
    out=response(current)
    grad=jax.grad(lambda f:response(f).thermal_absorbed)(current)
    fd=(response(current+1e-5).thermal_absorbed-response(current-1e-5).thermal_absorbed)/2e-5
    np.testing.assert_allclose(grad,fd,rtol=1e-10)
    assert grad==snow-soil
    assert jax.grad(lambda f:response(f).residual)(current)==0
    # Optical forcing plus the explicit source area exchange differentiates
    # as the actual thermal forcing, without changing the cached albedo.
    def varied_soil(value):
        return ground_shortwave_budget(jnp.array([value,snow,value]),jnp.array([.3,.6,.1]),
            .8*value+.2*snow,policy='source',cached_snow_fraction=.2)
    slope=jax.grad(lambda value:varied_soil(value).optical_absorbed+varied_soil(value).area_exchange)(soil)
    np.testing.assert_allclose(slope,.4,rtol=1e-13)
    actual=jax.jit(lambda f,old:ground_shortwave_budget(jnp.array([soil,snow,soil]),f,
        (1.-old)*soil+old*snow,policy='source',cached_snow_fraction=old))(
            jnp.array([[.3,.6,.1],[.8,.1,.1]]),jnp.array([.2,.7]))
    assert jnp.all(actual.valid)
    np.testing.assert_allclose(actual.area_exchange,[-41.,61.5],atol=1e-12)
    wrong=ground_shortwave_budget(jnp.array([soil,snow,soil]),jnp.array([.3,.6,.1]),
        out.optical_absorbed+1.,policy='source',cached_snow_fraction=old)
    assert not wrong.valid
    np.testing.assert_allclose(wrong.reconstruction_residual,-1.,atol=1e-12)
    bad_pond=ground_shortwave_budget(jnp.array([soil,snow,soil+1.]),jnp.array([.3,.6,.1]),
        out.optical_absorbed,policy='source',cached_snow_fraction=old)
    assert not bad_pond.valid


def test_invalid_domain_and_missing_source_configuration():
    with pytest.raises(ValueError,match='cached snow'):
        ground_shortwave_budget(jnp.ones(3),jnp.array([.3,.6,.1]),1.,policy='source')
    with pytest.raises(ValueError,match='policy'):
        ground_shortwave_budget(jnp.ones(3),jnp.array([.3,.6,.1]),1.,policy='guessed')
    assert not ground_shortwave_budget(jnp.ones(3),jnp.array([.3,.6,.2]),1.).valid
    assert not ground_shortwave_budget(jnp.array([-1.,1.,1.]),jnp.array([.3,.6,.1]),1.).valid
    assert not ground_shortwave_budget(jnp.ones(3),jnp.array([.3,.6,.1]),1.,
        policy='source',cached_snow_fraction=1.1).valid
