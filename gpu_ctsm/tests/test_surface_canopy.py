import importlib.util
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

spec=importlib.util.spec_from_file_location('surface_energy_example',Path(__file__).parents[1]/'examples/canopy_energy.py')
example=importlib.util.module_from_spec(spec);spec.loader.exec_module(example)
EVALUATE=jax.jit(lambda vc:example.evaluate(vcmax25top=vc,surface_layer=True))


def test_joint_surface_energy_gradient_and_closure():
    out=EVALUATE(50.)
    assert out.valid
    assert out.zeta<0.
    assert out.effective_wind>3.
    assert abs(out.energy.exchange.energy_residual)<=1e-5
    assert abs(out.energy.exchange.humidity_residual)<=1e-9
    np.testing.assert_allclose(out.stability_residual,0.,atol=1e-6)
    grad=jax.jit(jax.grad(lambda vc:example.evaluate(vcmax25top=vc,surface_layer=True).canopy.patch.leaf_gpp))(50.)
    eps=.001
    fd=(EVALUATE(50.+eps).canopy.patch.leaf_gpp-EVALUATE(50.-eps).canopy.patch.leaf_gpp)/(2*eps)
    np.testing.assert_allclose(grad,fd,rtol=2e-5,atol=1e-14)


def test_stable_night_batched_patches_and_failure_flags():
    night=jax.jit(lambda:example.evaluate(surface_layer=True,night=True))()
    assert night.valid
    assert 0.<night.zeta<=.5
    assert night.effective_wind==3.
    assert night.canopy.patch.leaf_gpp==0.
    batch=jax.jit(jax.vmap(lambda vc:example.evaluate(vcmax25top=vc,surface_layer=True)))(jnp.array([40.,60.]))
    assert np.all(batch.valid)
    assert batch.canopy.patch.leaf_gpp[1]>batch.canopy.patch.leaf_gpp[0]
    assert not jax.jit(lambda:example.evaluate(surface_layer=True,max_iterations=1))().valid
    assert not jax.jit(lambda:example.evaluate(surface_layer=True,leaf_tolerance=-1.))().valid
