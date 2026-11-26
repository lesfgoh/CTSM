import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.running_summary import FixedWindowDefinition,FixedWindowSummary,fuse_fixed_window

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/summary_fusion_reference.json').read_text())


def inputs(case):
    d=FixedWindowDefinition(jnp.array(86400.),jnp.array(3600.),jnp.array(24,jnp.int32))
    return tuple(FixedWindowSummary(d,*(jnp.array(x) for x in REFERENCE[key]),jnp.array(case[key+'_index'],jnp.int32))
        for key in ('recipient','donor'))


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_original_fixed_window_fusion_clock_and_zero_boundary(case):
    recipient,donor=inputs(case)
    out=jax.jit(fuse_fixed_window)(recipient,donor,case['weight'])
    assert bool(out.valid)==case['valid']
    if case['valid']:np.testing.assert_allclose(out.state[1:],case['expected'],rtol=1e-15)
    else:jax.tree.map(np.testing.assert_array_equal,out.state,recipient)


def test_zero_index_bypasses_even_populated_completed_window_means_and_gradients():
    recipient,donor=inputs(REFERENCE['cases'][1])
    out=fuse_fixed_window(recipient,donor,.4)
    assert out.valid
    jax.tree.map(np.testing.assert_array_equal,out.state,recipient)
    assert jax.jit(jax.grad(lambda w:fuse_fixed_window(recipient,donor,w).state.mean))(.4)==0.
    recipient,donor=inputs(REFERENCE['cases'][0])
    derivative=jax.jit(jax.grad(lambda w:fuse_fixed_window(recipient,donor,w).state.mean))(.4)
    np.testing.assert_allclose(derivative,recipient.mean-donor.mean,rtol=1e-15)


def test_cadence_mismatch_bad_weight_and_nonfinite_state_restore_recipient():
    recipient,donor=inputs(REFERENCE['cases'][0])
    cadence=donor._replace(definition=donor.definition._replace(update_period=jnp.array(1800.)))
    invalid=donor._replace(mean=jnp.array(jnp.nan))
    for other,weight in ((cadence,.4),(invalid,.4),(donor,1.1)):
        out=fuse_fixed_window(recipient,other,weight)
        assert not out.valid
        jax.tree.map(np.testing.assert_array_equal,out.state,recipient)
