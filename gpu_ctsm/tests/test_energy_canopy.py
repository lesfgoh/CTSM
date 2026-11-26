import importlib.util
from pathlib import Path

import jax
jax.config.update('jax_enable_x64',True)
import numpy as np

spec=importlib.util.spec_from_file_location('energy_example',Path(__file__).parents[1]/'examples/canopy_energy.py')
example=importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)
EVALUATE=jax.jit(example.evaluate)


def test_coupled_temperature_humidity_and_physiology_gradient():
    out=EVALUATE()
    assert out.valid
    assert abs(out.energy.exchange.energy_residual)<1e-5
    assert abs(out.energy.exchange.humidity_residual)<1e-9
    assert out.canopy.patch.leaf_gpp>0.
    assert np.isfinite(out.canopy.patch.stomatal_resistance)
    gradient=jax.jit(jax.grad(lambda vc:example.evaluate(vcmax25top=vc).canopy.patch.leaf_gpp))(50.)
    eps=.001
    fd=(EVALUATE(vcmax25top=50.+eps).canopy.patch.leaf_gpp-EVALUATE(vcmax25top=50.-eps).canopy.patch.leaf_gpp)/(2*eps)
    assert gradient>0.
    np.testing.assert_allclose(gradient,fd,rtol=2e-5,atol=1e-14)


def test_day_night_store_budget_and_failure_propagation():
    day=EVALUATE()
    night=jax.jit(lambda water,t:example.evaluate(liquid_water=water,initial_temperature=t,night=True))(
        day.energy.water.liquid,day.energy.temperature)
    assert day.valid and night.valid
    assert night.canopy.patch.leaf_gpp==0.
    assert night.canopy.patch.leaf_dark_respiration>0.
    loss=(day.energy.exchange.wet_evaporation+night.energy.exchange.wet_evaporation)*1800.
    np.testing.assert_allclose(night.energy.water.liquid+night.energy.water.snow+loss,.05,atol=1e-11)
    failed=jax.jit(lambda:example.evaluate(leaf_tolerance=-1.))()
    assert not failed.valid
    capped=jax.jit(lambda:example.evaluate(max_iterations=1))()
    assert not capped.valid
