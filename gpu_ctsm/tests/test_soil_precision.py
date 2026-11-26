"""Strict source thresholds and linked C/N truncation receipts."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.soil_precision import soil_precision_control
from gpu_ctsm.state.soil_biogeochemistry import SoilBiogeochemistryState
from gpu_ctsm.state.soil_nitrogen import SoilNitrogenState
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/soil_precision_reference.json').read_text())


def state(c):
    return SoilBiogeochemistryState(jnp.array(c['carbon']),SoilNitrogenState(jnp.array(c['organic']),jnp.array(c['ammonium']),jnp.array(c['nitrate'])))


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_native_precision_body_and_truncation_sinks(case):
    old=state(case);out=jax.jit(soil_precision_control)(old);expected=case['expected']
    np.testing.assert_array_equal(out.state.carbon,expected['carbon'])
    for field in ['organic','ammonium','nitrate']:
        np.testing.assert_array_equal(getattr(out.state.nitrogen,field),expected[field])
    for field in ['carbon_truncation','nitrogen_truncation']:
        np.testing.assert_allclose(jnp.array(case[field])+getattr(out,field),expected[field],rtol=1e-15,atol=1e-25)
    np.testing.assert_allclose(jnp.sum(out.state.carbon-old.carbon,axis=-1)+out.carbon_truncation,0.,atol=1e-24)
    np.testing.assert_allclose(jnp.sum(out.state.nitrogen.organic-old.nitrogen.organic,axis=-1)+out.nitrogen_truncation,0.,atol=1e-15)
    expected_valid=(all(v>=0. for field in ['ammonium','nitrate'] for v in expected[field])
        and all(v>=0. for key in ['carbon','organic'] for row in expected[key] for v in row))
    assert bool(out.valid)==expected_valid


def test_mineral_import_separate_from_organic_sink_and_conditional_ad():
    old=state(REFERENCE['cases'][4]);out=soil_precision_control(old)
    np.testing.assert_allclose(out.mineral_import,[1.01e-13,9.99e-13,0.],rtol=1e-15)
    c=state(REFERENCE['cases'][1])
    derivative=jax.grad(lambda carbon:jnp.sum(soil_precision_control(c._replace(carbon=carbon)).state.carbon))(c.carbon)
    np.testing.assert_array_equal(derivative,jnp.where(jnp.abs(c.carbon)<1e-8,0.,1.))
    assert jnp.all(jax.vmap(lambda scale:soil_precision_control(c._replace(carbon=c.carbon*scale)).valid)(jnp.array([1.,2.])))
