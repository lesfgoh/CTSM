import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from gpu_ctsm.biogeophys.canopy_profiles import (
    absorbed_par_to_leaf, canopy_profiles, map_canopy_layers)
from test_rates import parameters


def profile(**overrides):
    inputs = dict(total_lai=jnp.array([.5,1.,.25]), lai_above=2.,
                  vcmax25top=50., jmax25top=83.5, kp25top=1e6,
                  leaf_n_top=1.5, nitrogen_decay_slope=.00963,
                  nitrogen_decay_intercept=2.43, leaf_temperature=303.15,
                  daylength_factor=.9, btran=.6, rate_parameters=parameters(),
                  respiration_base=2.525e-6)
    return canopy_profiles(**(inputs | overrides))


@pytest.mark.parametrize('respiration_model', ['ryan','atkin'])
def test_compiled_fortran_profile(respiration_model):
    case = json.loads((Path(__file__).parents[1] / 'fixtures/profile_reference.json').read_text())
    options = {} if respiration_model == 'ryan' else dict(
        respiration_base=1.2, growth_temperature=298.15,
        respiration_decay_slope=.00963, respiration_decay_intercept=2.)
    out = jax.jit(lambda: profile(respiration_model=respiration_model, **options))()
    for name in ('cumulative_lai','nitrogen_scaler'):
        np.testing.assert_allclose(getattr(out,name), case['expected'][name], rtol=2e-14)
    np.testing.assert_allclose(out.respiration, case['expected'][respiration_model], rtol=2e-14)
    for name in out.rates._fields:
        np.testing.assert_allclose(getattr(out.rates,name), case['expected'][name], rtol=2e-14)
    par = absorbed_par_to_leaf(jnp.array([.5,0.,1e-10,.5,.5]), jnp.array([20.,20.,20.,-1.,0.]))
    np.testing.assert_allclose(par, case['convert_par'])


def test_masked_profiles_and_lai_gradients():
    lai = jnp.array([[.5,1.,.25,np.nan],[np.nan]*4])
    mask = jnp.array([[True,True,True,False],[False]*4])
    def run(lai):
        return profile(total_lai=lai, lai_above=jnp.array([2.,np.nan]),
                       leaf_temperature=jnp.array([303.15,np.nan]), active=mask)
    out = jax.jit(run)(lai)
    np.testing.assert_allclose(out.respiration[0,:3], profile().respiration)
    for x in jax.tree_util.tree_leaves(out):
        assert np.all(np.isfinite(x))
        np.testing.assert_array_equal(x[1],0.)
    gradient = jax.jit(jax.grad(lambda x: run(x).rates.vcmax.sum()))(lai)
    assert np.all(np.isfinite(gradient))
    assert gradient[0,0] < 0.
    np.testing.assert_array_equal(gradient[1],0.)
    eps = 1e-5
    fd = (run(lai.at[0,0].add(eps)).rates.vcmax.sum() - run(lai.at[0,0].add(-eps)).rates.vcmax.sum()) / (2*eps)
    np.testing.assert_allclose(gradient[0,0], fd, rtol=1e-8)


def test_cohort_mapping_batch_duplicates_and_invalid_indices():
    values = jnp.arange(2*2*3*4., dtype=float).reshape(2,2,3,4)
    canopy = jnp.array([1,0,1,-1,2])
    pft = jnp.array([2,1,2,-1,0])
    active = jnp.array([True,True,True,False,True])
    out = jax.jit(map_canopy_layers)(values,canopy,pft,active=active)
    assert out.valid.shape == (2,5)
    np.testing.assert_array_equal(out.values[:,0],values[:,1,2])
    np.testing.assert_array_equal(out.values[:,1],values[:,0,1])
    np.testing.assert_array_equal(out.values[:,2],values[:,1,2])
    np.testing.assert_array_equal(out.values[:,3:],0.)
    np.testing.assert_array_equal(out.valid,[[True,True,True,True,False]]*2)
    gradient = jax.grad(lambda x: map_canopy_layers(x,canopy,pft,active=active).values.sum())(values)
    np.testing.assert_array_equal(gradient[:,1,2],2.)
    np.testing.assert_array_equal(gradient[:,0,1],1.)
    with pytest.raises(ValueError,match='integers'):
        map_canopy_layers(values, jnp.array([.5]), jnp.array([1]))


def test_profile_model_requires_explicit_inputs():
    with pytest.raises(ValueError,match='Atkin'):
        profile(respiration_model='atkin')
