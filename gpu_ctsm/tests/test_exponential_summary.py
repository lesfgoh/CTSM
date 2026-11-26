"""Complete native EMA clocks, NaN sentinel histories, fusion/copy and AD."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.exponential_summary import (initialize_exponential,update_exponential,
    copy_exponential,fuse_exponential,exponential_valid)

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/exponential_summary_reference.json').read_text())


def initial(value,index=None):
    return initialize_exponential(value,REFERENCE['update_period'],period=REFERENCE['period'],
        offset=None if index is None else index*REFERENCE['update_period']).state


def flat(state):return np.array([*state[1:],],dtype=float)


@pytest.mark.parametrize('case',REFERENCE['sequences'])
def test_complete_native_ema_initialization_and_update_sequence(case):
    receipt=initialize_exponential(case['initial'],REFERENCE['update_period'],period=REFERENCE['period'],offset=case['offset'])
    assert receipt.valid
    expected=np.array(case['expected'],dtype=float)
    np.testing.assert_allclose(flat(receipt.state),expected[0],rtol=2e-15,equal_nan=True)
    def step(state,value):
        result=update_exponential(state,value)
        return result.state,result
    _,out=jax.jit(lambda s,v:jax.lax.scan(step,s,v))(receipt.state,jnp.array(case['values']))
    assert jnp.all(out.valid)
    values=np.stack([np.asarray(x) for x in out.state[1:]],axis=-1)
    np.testing.assert_allclose(values,expected[1:],rtol=2e-15,equal_nan=True)


@pytest.mark.parametrize('case',REFERENCE['fusions'])
def test_complete_native_ema_fusion_initialized_and_unknown_clock_cases(case):
    ri,di=case['recipient_index'],case['donor_index']
    recipient=initial(10. if ri else None,ri if ri else None)
    donor=initial(100. if di else None,di if di else None)
    out=jax.jit(fuse_exponential)(recipient,donor,case['weight'])
    assert out.valid and exponential_valid(out.state)
    np.testing.assert_allclose(flat(out.state),np.array(case['expected'],dtype=float),rtol=2e-15,equal_nan=True)


@pytest.mark.parametrize('case',REFERENCE['copies'])
def test_complete_native_ema_copy_preserves_unknown_or_initialized_donor(case):
    ri,di=case['recipient_index'],case['donor_index']
    recipient=initial(10. if ri else None,ri if ri else None)
    donor=initial(100. if di else None,di if di else None)
    out=jax.jit(copy_exponential)(recipient,donor)
    assert out.valid
    np.testing.assert_allclose(flat(out.state),np.array(case['expected'],dtype=float),rtol=2e-15,equal_nan=True)


def test_unknown_histories_do_not_poison_reverse_derivatives_of_first_sample_or_fusion():
    unknown=initial(None)
    np.testing.assert_allclose(jax.jit(jax.grad(lambda x:update_exponential(unknown,x).state.mean))(8.),1.,rtol=1e-15)
    recipient=initial(10.,1)
    def mean(weight):return fuse_exponential(recipient,unknown,weight).state.mean
    assert jax.jit(jax.grad(mean))(.3)==0.
    donor=initial(100.,3)
    assert jax.jit(jax.grad(lambda w:fuse_exponential(unknown,donor,w).state.mean))(.3)==0.
    np.testing.assert_allclose(jax.jit(jax.grad(lambda w:fuse_exponential(recipient,donor,w).state.mean))(.3),-90.,rtol=1e-15)


def test_capped_ema_weight_and_parameter_derivatives_match_closed_linear_recurrence():
    state=initial(10.,3)
    values=jnp.array([2.,4.,8.])
    def value(values):
        def step(s,x):return update_exponential(s,x).state,None
        return jax.lax.scan(step,state,values)[0].mean
    derivative=jax.jit(jax.grad(value))(values)
    np.testing.assert_allclose(derivative,[4./27.,2./9.,1./3.],rtol=2e-15)


def test_invalid_value_weight_or_cadence_restores_all_summary_fields():
    recipient=initial(10.,1);donor=initial(100.,3)
    bad=donor._replace(definition=donor.definition._replace(period=jnp.array(7200.)))
    for out in (update_exponential(recipient,jnp.nan),fuse_exponential(recipient,donor,1.1),
            fuse_exponential(recipient,bad,.3),copy_exponential(recipient,bad)):
        assert not out.valid
        jax.tree.map(np.testing.assert_array_equal,out.state,recipient)
    assert not initialize_exponential(10.,3600.,period=10000.).valid
    assert not initialize_exponential(10.,3600.,offset=-1.).valid
