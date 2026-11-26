import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.radiation.snicar import adding_doubling

CASES=json.loads((Path(__file__).parents[1]/'fixtures/snicar_solver_reference.json').read_text())['cases']


@pytest.mark.parametrize('case',CASES)
def test_compiled_snicar_adding_doubling(case):
    args=[jnp.asarray(case[name])[:,None] for name in ('tau','omega','g')]
    out=jax.jit(adding_doubling)(*args,jnp.array([case['substrate']]),case['mu'])
    assert out.valid
    expected=case['expected']
    np.testing.assert_allclose(out.albedo[:,0],expected['albedo'],rtol=2e-12,atol=2e-13)
    np.testing.assert_allclose(out.absorption[:,:,0],np.array(expected['absorption']).T,rtol=2e-12,atol=2e-13)
    np.testing.assert_allclose(out.raw_absorption[:,:,0],np.array(expected['raw_absorption']).T,rtol=2e-12,atol=2e-13)
    np.testing.assert_allclose(out.energy_residual[:,0],expected['energy_residual'],rtol=0.,atol=2e-13)


def test_snicar_spectral_batches_and_masked_padding_match_explicit_prefix():
    case=CASES[3]
    values=[jnp.asarray(case[n])[:,None] for n in ('tau','omega','g')]
    base=adding_doubling(*values,jnp.array([.3]),.7)
    pad=[jnp.pad(v,((0,3),(0,0)),constant_values=jnp.nan) for v in values]
    active=jnp.array([True,True,False,False,False])
    out=jax.jit(lambda t:adding_doubling(t,pad[1],pad[2],jnp.array([.3]),.7,active=active))(pad[0])
    assert out.valid
    np.testing.assert_allclose(out.albedo,base.albedo,rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(out.absorption[:2],base.absorption[:2],rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(out.absorption[-1],base.absorption[-1],rtol=1e-13,atol=1e-13)
    np.testing.assert_array_equal(out.absorption[2:-1],0.)
    grad=jax.jit(jax.grad(lambda t:jnp.sum(adding_doubling(t,pad[1],pad[2],jnp.array([.3]),.7,active=active).albedo)))(pad[0])
    assert jnp.all(jnp.isfinite(grad))
    np.testing.assert_array_equal(grad[2:],0.)
    band_inputs=[jnp.concatenate((v,v*1.01),axis=-1) for v in values]
    batch=adding_doubling(*band_inputs,jnp.array([.3,.2]),jnp.array([.7,.5]))
    assert batch.albedo.shape==(2,2,2) and jnp.all(batch.valid)
    assert not adding_doubling(*pad,jnp.array([.3]),.7,active=jnp.array([True,False,True,False,False])).valid


def test_snicar_mixed_optical_property_gradients_and_failure_flags():
    x=jnp.array([2.,.95,.7])
    def response(v):
        out=adding_doubling(v[0,None,None],v[1,None,None],v[2,None,None],jnp.array([.2]),.7)
        return jnp.concatenate((out.albedo[:,0],out.absorption[0,:,0]))
    f=jax.jit(response);eps=1e-5
    analytic=jax.jit(jax.jacrev(response))(x)
    numeric=jnp.stack([(f(x+jnp.eye(3)[k]*eps)-f(x-jnp.eye(3)[k]*eps))/(2*eps) for k in range(3)],axis=-1)
    np.testing.assert_allclose(analytic,numeric,rtol=2e-6,atol=1e-9)
    for bad in (jnp.array([-1.,.95,.7]),jnp.array([2.,1.,.7]),jnp.array([2.,.95,1.])):
        assert not adding_doubling(bad[0,None,None],bad[1,None,None],bad[2,None,None],jnp.array([.2]),.7).valid
    assert not adding_doubling(jnp.ones((1,1)),jnp.full((1,1),.9),jnp.full((1,1),.7),jnp.array([.2]),0.).valid
