"""Native perched/frozen water-table rules and stream-coefficient diagnosis."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.methane_hydrology import methane_water_table,tws_inundation
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_hydrology_reference.json').read_text())


@pytest.mark.parametrize('case',REFERENCE['water_table'],ids=lambda c:c['name'])
def test_compiled_native_water_table(case):
    out=jax.jit(methane_water_table)(*(jnp.array(case[k]) for k in ['temperature','water_volume','porosity','saturation_threshold']))
    assert out.valid
    np.testing.assert_array_equal([out.layer,out.perch],case['expected'])


@pytest.mark.parametrize('case',REFERENCE['tws'],ids=lambda c:c['name'])
def test_compiled_native_tws_diagnosis(case):
    out=jax.jit(tws_inundation)(*(jnp.array(case[k]) for k in ['total_water_storage','slope','intercept']))
    assert out.valid
    np.testing.assert_allclose(out.fraction,case['expected'],rtol=1e-14)


def test_tws_gradient_batching_and_single_physical_layer():
    assert jax.grad(lambda tws:tws_inundation(tws,.0001,-.05).fraction)(1000.)==.0001
    assert jax.grad(lambda tws:tws_inundation(tws,.0001,-.05).fraction)(0.)==0.
    out=methane_water_table(jnp.array([[280.],[260.]]),jnp.array([[.1],[.5]]),jnp.array([[.5],[.5]]),.9)
    np.testing.assert_array_equal(out.layer,[1,0]);assert jnp.all(out.valid)
    assert not methane_water_table(jnp.array([jnp.nan]),jnp.array([.1]),jnp.array([.5]),.9).valid
    assert not tws_inundation(100.,jnp.nan,0.).valid
