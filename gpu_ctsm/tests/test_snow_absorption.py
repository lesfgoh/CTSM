import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.radiation.snow_absorption import snow_layer_shortwave

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/snow_absorption_reference.json').read_text())


def run(case,**changes):
    inputs={k:jnp.asarray(v) for k,v in case.items() if k!='expected'}
    inputs.update(changes)
    return jax.jit(snow_layer_shortwave)(**inputs)


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_source_layer_redistribution(case):
    out=run(case)
    assert out.valid
    for name,value in case['expected'].items():
        np.testing.assert_allclose(getattr(out,name),value,rtol=1e-14,atol=1e-13)
    np.testing.assert_allclose(out.current_absorbed.sum(),case['snow_absorbed'],atol=1e-13)


def test_padding_gradient_and_batched_topology():
    case=REFERENCE['cases'][0]
    coeff=jnp.array(case['absorption']).at[2:5].set(jnp.nan)
    out=run(case,absorption=coeff)
    assert out.valid
    grad=jax.grad(lambda a:run(case,absorption=a).current_absorbed.sum())(coeff)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.all(grad[2:5]==0)
    # Change solar forcing together with the matching mean/snow totals.
    def response(scale):
        return run(case,direct=scale*jnp.array(case['direct']),diffuse=scale*jnp.array(case['diffuse']),
            ground_absorbed=scale*case['ground_absorbed'],snow_absorbed=scale*case['snow_absorbed']).current_absorbed
    np.testing.assert_allclose(jax.jacfwd(response)(1.),out.current_absorbed,atol=1e-12)
    cases=REFERENCE['cases'][:3]
    inputs={k:jnp.array([c[k] for c in cases]) for k in case if k!='expected'}
    batch=jax.jit(snow_layer_shortwave)(**inputs)
    assert jnp.all(batch.valid)
    for i,c in enumerate(cases):np.testing.assert_allclose(batch.absorbed[i],c['expected']['absorbed'],atol=1e-13)


def test_invalid_prefix_and_no_layer_unused_cache():
    case=REFERENCE['cases'][0]
    assert not run(case,active=jnp.array([False,True,False,False,False])).valid
    no_layers=REFERENCE['cases'][4]
    out=run(no_layers,absorption=jnp.full((6,2,2),jnp.nan))
    assert out.valid
    assert jnp.all(out.current_absorbed[:-1]==0)
