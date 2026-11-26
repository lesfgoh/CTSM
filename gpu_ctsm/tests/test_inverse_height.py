import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.allometry import HeightParameters,diameter_from_height,height_allometry

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/inverse_height_reference.json').read_text())


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_inverse_height_and_native_diagnostic_match_compiled_complete_procedures(case):
    p=HeightParameters(*case['p'],1e6)
    out=jax.jit(lambda h:diameter_from_height(h,p,mode=case['mode']))(jnp.array(case['height']))
    assert out.valid
    np.testing.assert_allclose([out.value,out.derivative],case['expected'],rtol=3e-13)
    np.testing.assert_allclose(height_allometry(out.value,p,mode=case['mode']).value,case['height'],rtol=2e-13)
    f=lambda h:diameter_from_height(h,p,mode=case['mode']).value
    derivative=jax.jit(jax.grad(f))(jnp.array(case['height']));epsilon=1e-4
    np.testing.assert_allclose(derivative,(f(case['height']+epsilon)-f(case['height']-epsilon))/(2*epsilon),rtol=2e-7)
    if case['mode']==5:assert abs(derivative-out.derivative)>1e-4


def test_asymptote_and_inactive_invalid_payloads():
    for mode in (2,5):
        p=HeightParameters(40.,-.04 if mode==2 else .8,.7 if mode==2 else 30.,1e6)
        assert not diameter_from_height(40.,p,mode=mode).valid
    for mode in range(1,6):
        p=HeightParameters(*(jnp.nan for _ in range(4)))
        out=diameter_from_height(jnp.nan,p,mode=mode,active=False)
        assert out.valid and out.value==0. and out.derivative==0.
