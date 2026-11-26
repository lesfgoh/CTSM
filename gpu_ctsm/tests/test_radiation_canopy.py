import importlib.util
from pathlib import Path

import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

spec=importlib.util.spec_from_file_location('radiation_example',Path(__file__).parents[1]/'examples/radiation_canopy.py')
example=importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)
EVALUATE=jax.jit(example.evaluate)


def test_complete_radiation_canopy_gradient():
    out=EVALUATE()
    assert out.valid
    assert out.canopy.patch.leaf_gpp>0.
    assert out.shortwave.valid
    assert out.canopy.converged
    np.testing.assert_allclose(out.canopy.patch.exposed_lai,1.5)
    # LAI influences both shortwave transport and biochemical nitrogen profiles.
    grad=jax.jit(jax.grad(lambda lai: example.evaluate(lai_scale=lai).canopy.patch.leaf_gpp))(1.)
    eps=1e-4
    fd=(EVALUATE(lai_scale=1.+eps).canopy.patch.leaf_gpp-EVALUATE(lai_scale=1.-eps).canopy.patch.leaf_gpp)/(2*eps)
    assert np.isfinite(grad) and grad>0.
    np.testing.assert_allclose(grad,fd,rtol=1e-6,atol=1e-14)


def test_radiation_canopy_night_and_failure_propagation():
    night=EVALUATE(coszen=-.2)
    assert night.valid
    np.testing.assert_array_equal(night.canopy.patch.leaf_gpp,0.)
    assert night.canopy.patch.leaf_dark_respiration>0.
    assert not EVALUATE(tolerance_pa=-1.).valid
    assert not EVALUATE(cohort_nleaf=jnp.array([4,3])).valid
    out=EVALUATE(cohort_nleaf=jnp.array([2,3]))
    assert out.valid
    np.testing.assert_array_equal(out.canopy.layers.gross[0,2],0.)
