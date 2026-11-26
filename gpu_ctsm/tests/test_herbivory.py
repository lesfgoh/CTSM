import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.herbivory import GrazingInputs,graze
from gpu_ctsm.biogeochem.turnover import carbon_total,maintenance_turnover
from gpu_ctsm.driver.carbon_day import carbon_day_stage
from gpu_ctsm.state.carbon import CohortPlantState,DailyCarbonState
from test_vegetation import POOLS,PARAMS,targets

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/herbivory_reference.json').read_text())
INPUT=GrazingInputs(.2,.5,10.,5.,7.5,1.,False,True,.7)


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_grazing_leaf_loss_and_carbon_destinations(case):
    expected=np.array(case['expected'])
    depth=expected[1] if expected[1]>0 else case['p1']*case['height']
    inputs=GrazingInputs(case['rate'],case['palatability'],case['height'],depth,
        case['maximum_height'],case['lai'],case['land_use']==5,bool(case['woody']),case['efficiency'])
    out=jax.jit(graze)(POOLS,inputs,case['npp'])
    actual=jnp.concatenate((jnp.atleast_1d(out.fraction),out.pools.leaf,
        out.by_age+jnp.array([.1,.2,.3]),jnp.array([out.litter,out.atmosphere])))
    np.testing.assert_allclose(actual,np.r_[expected[0],expected[2:]],rtol=1e-13,atol=1e-14)
    assert bool(out.valid)==(expected[0]<=1.)
    assert abs(out.residual)<1e-10


def test_grazing_source_gate_padding_batch_and_conditional_gradients():
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.full_like(jnp.asarray(x),jnp.nan))),POOLS)
    inputs=jax.tree.map(lambda x:jnp.array([x,x]) if isinstance(x,bool) else jnp.array([x,jnp.nan]),INPUT)
    out=jax.jit(lambda p:graze(p,inputs,jnp.array([1.,jnp.nan]),active=jnp.array([True,False])))(batch)
    assert jnp.all(out.valid)
    assert out.consumed[1]==0.
    f=lambda h:graze(POOLS,INPUT._replace(height=h),1.).consumed
    derivative=jax.grad(f)(10.);eps=1e-5
    np.testing.assert_allclose(derivative,(f(10.+eps)-f(10.-eps))/(2.*eps),rtol=1e-9)
    assert derivative<0.
    # No crown calculation is consumed when NPP disables grazing.
    disabled=graze(POOLS,INPUT._replace(height=jnp.nan,crown_depth=0.),0.)
    assert disabled.valid and disabled.consumed==0.
    assert not graze(POOLS,INPUT._replace(crown_depth=0.),1.).valid
    assert not graze(POOLS,INPUT._replace(carbon_use_efficiency=1.1),1.).valid


def test_daily_budget_grazing_then_turnover_and_separate_allocation_receipts():
    state=CohortPlantState(10.,POOLS);buffer=DailyCarbonState(.1,.02,0.,86400.)
    def run(rate):
        return carbon_day_stage(state,buffer,targets(),PARAMS,.25,1.,1,False,
            grazing=INPUT._replace(rate=rate))
    out=jax.jit(run)(.2)
    assert out.valid and out.herbivory.valid
    expected=maintenance_turnover(out.herbivory.pools,PARAMS,1,True,False)
    jax.tree.map(np.testing.assert_allclose,out.turnover,expected)
    assert out.herbivory.litter>0. and out.herbivory.atmosphere>0.
    total=(carbon_total(out.state.carbon)+carbon_total(out.turnover.litter)+out.pending_carbon
        +out.herbivory.litter+out.herbivory.atmosphere)
    np.testing.assert_allclose(total,carbon_total(state.carbon)+out.budget.net,atol=1e-12)
    assert abs(out.carbon_residual)<1e-10
    f=lambda rate:carbon_total(run(rate).state.carbon)+run(rate).pending_carbon
    eps=1e-5
    np.testing.assert_allclose(jax.grad(f)(.2),(f(.2+eps)-f(.2-eps))/(2.*eps),rtol=1e-8,atol=1e-9)
    negative=carbon_day_stage(state,DailyCarbonState(0.,.01,0.,86400.),targets(),PARAMS,.25,1.,1,False,grazing=INPUT)
    assert negative.valid and negative.herbivory.consumed==0.
