"""Pinned Fortran masses/slopes, allocation branches and differentiable ledgers."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.allometry import HeightParameters,LeafParameters,allometric_targets
from gpu_ctsm.biogeochem.woody_allometry import WoodyParameters,AllocationTargets,woody_allometry,allocation_targets
from gpu_ctsm.biogeochem.allocation import allocate_phase_two
from gpu_ctsm.biogeochem.turnover import TurnoverParameters,carbon_total
from gpu_ctsm.driver.carbon_day import carbon_day_stage
from gpu_ctsm.state.carbon import CohortCarbonPools,CohortPlantState,DailyCarbonState

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/woody_reference.json').read_text())
HEIGHT=HeightParameters(1.1,.6,0.,30.)
LEAF=LeafParameters(.1,.8,.2,.6,2.,.02,30.)
WOOD=WoodyParameters(.07,.98,.5,.93,.7,.3,10.,.1)
TARGETS=AllocationTargets(1.2,.8,3.,5.,1.,True)
POOLS=CohortCarbonPools(jnp.array([.1,.2,.3]),.4,2.,3.,.2,.1)


def woody(d=10.,mode=3,config=0,cap=False,active=True):
    p=WOOD._replace(leaf_area_per_sapwood_intercept=.0001,leaf_area_per_sapwood_slope=0.) if cap else WOOD
    return woody_allometry(d,HEIGHT,LEAF,p,.6,.25 if config==1 else 0.,
        .5 if config in (1,3) else 1.,height_mode=3,leaf_mode=2,wood_mode=mode,
        sapwood_mode=2 if config>=2 else 1,active=active)


@pytest.mark.parametrize('i',range(21))
def test_source_woody_masses_slopes_area_and_actual_mass_gradients(i):
    mode,config=(i//4+1,i%4) if i<20 else (2,0)
    evaluate=lambda d:woody(d,mode,config,i==20)
    out=jax.jit(evaluate)(10.)
    assert out.valid
    values=[]
    for component in (out.aboveground,out.belowground,out.sapwood,out.structural):
        values.extend([component.value,component.derivative])
    values.append(out.sapwood_area)
    np.testing.assert_allclose(values,REFERENCE['woody'][i],rtol=2e-12,atol=1e-14)
    assert bool(out.legacy_slope_mismatch)==(config==3)
    for name in ('aboveground','belowground','sapwood','structural'):
        derivative=jax.grad(lambda d:getattr(evaluate(d),name).value)(10.)
        expected=getattr(out,name).derivative
        if config==3 and name=='sapwood':expected*=.5
        if config==3 and name=='structural' and mode!=1:
            expected=.5*(out.aboveground.derivative+out.belowground.derivative)
        np.testing.assert_allclose(derivative,expected,rtol=2e-12,atol=1e-14)
    if i==20:
        assert out.sapwood_capped
        np.testing.assert_allclose(out.sapwood.value,.95*(out.aboveground.value+out.belowground.value))
        assert out.sapwood_area>1000*woody(mode=2).sapwood_area


@pytest.mark.parametrize('i',range(8))
def test_source_phase_two_and_preserved_mass(i):
    p=POOLS if i!=4 else POOLS._replace(leaf=jnp.ones(3),fine_root=1.,sapwood=4.,structural=7.,storage=2.)
    b=[0.,.05,2.,10.,1.,.5,-.1,1.][i]
    out=jax.jit(allocate_phase_two)(p,TARGETS,b,hydraulic_dormant=i==5)
    np.testing.assert_allclose([out.pools.leaf[0],out.pools.leaf.sum(),out.pools.fine_root,
        out.pools.sapwood,out.pools.structural,out.pools.storage,out.remaining],
        REFERENCE['phase_two'][i],atol=1e-14,rtol=1e-13)
    assert bool(out.valid)==(i!=6)
    assert abs(out.residual)<1e-12
    if i==4:np.testing.assert_allclose(carbon_total(out.pools),carbon_total(p))
    if i!=6:
        def f(net):
            result=allocate_phase_two(p,TARGETS,net,hydraulic_dormant=i==5)
            return carbon_total(result.pools)+result.remaining
        np.testing.assert_allclose(jax.grad(f)(b),1.,atol=1e-14)


def test_masked_batches_invalid_parameters_and_daily_composition():
    mask=jnp.array([True,False])
    out=jax.jit(lambda d:woody(d,active=mask))(jnp.array([10.,jnp.nan]))
    assert jnp.all(out.valid) and out.sapwood.value[1]==0.
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.full_like(jnp.asarray(x),jnp.nan))),POOLS)
    paid=jax.jit(allocate_phase_two)(batch,TARGETS,jnp.array([2.,jnp.nan]),active=mask)
    assert jnp.all(paid.valid) and paid.remaining[1]==0.
    assert not allocate_phase_two(POOLS,TARGETS._replace(sapwood=jnp.nan),2.).valid
    leaf=allometric_targets(10.,HEIGHT,LEAF,.6,0.,1.,1.,1.2,.5,height_mode=3,leaf_mode=2)
    targets=allocation_targets(leaf,woody())
    params=TurnoverParameters(10.,2.,jnp.array([.1,.5,2.]),jnp.array([.2,1.,4.]),.5)
    stage=jax.jit(lambda gross:carbon_day_stage(CohortPlantState(10.,POOLS),
        DailyCarbonState(gross,.02,0.,86400.),targets,params,.25,1.,1,False,phase_two=True))(.1)
    assert stage.valid and stage.target_allocation.valid
    np.testing.assert_allclose(carbon_total(stage.state.carbon)+carbon_total(stage.turnover.litter)+stage.pending_carbon,
        carbon_total(POOLS)+stage.budget.net,atol=1e-12)


@pytest.mark.parametrize('i',range(8))
def test_source_diameter_correction_and_finite_iteration_gradients(i):
    from gpu_ctsm.biogeochem.diameter import correct_diameter
    is_woody=i not in (3,4,5)
    d=40. if i==5 else 10.
    elong=.5 if i==2 else .4 if i==4 else 0. if i==7 else 1.
    eleaf=.8 if i==4 else 1.
    damage=.25 if i==2 else 0.
    def evaluate(actual):
        return correct_diameter(d,actual,HEIGHT,LEAF,WOOD,.6,damage,eleaf,elong,
            woody=is_woody,height_mode=3,leaf_mode=3 if i==5 else 2,wood_mode=3)
    expected_d,expected_h,actual=REFERENCE['diameter'][i]
    out=jax.jit(evaluate)(actual)
    np.testing.assert_allclose([out.diameter,out.height],[expected_d,expected_h],atol=2e-11,rtol=1e-12)
    assert bool(out.valid)==(i not in (5,7))
    assert bool(out.unresolved)==(i in (5,7))
    assert bool(out.legacy_leaf_elongation_mismatch)==(i==4)
    assert out.increment>=0.
    if i==1:assert out.rejected_steps>0
    if i not in (5,7):
        response=lambda a:evaluate(a).diameter
        eps=actual*1e-5
        np.testing.assert_allclose(jax.jit(jax.grad(response))(actual),
            (response(actual+eps)-response(actual-eps))/(2*eps),rtol=2e-6,atol=1e-9)


def test_diameter_masked_batch_and_invalid_inputs():
    from gpu_ctsm.biogeochem.diameter import correct_diameter
    out=jax.jit(lambda d,m:correct_diameter(d,m,HEIGHT,LEAF,WOOD,.6,0.,1.,1.,
        woody=True,height_mode=3,leaf_mode=2,wood_mode=3,active=jnp.array([True,False])))(
            jnp.array([10.,jnp.nan]),jnp.array([20.,jnp.nan]))
    assert jnp.all(out.valid) and out.diameter[1]==0. and out.height[1]==0.
    invalid=correct_diameter(10.,-1.,HEIGHT,LEAF,WOOD,.6,0.,1.,1.,woody=True,
        height_mode=3,leaf_mode=2,wood_mode=3)
    assert not invalid.valid


def test_daily_correction_precedes_target_allocation_and_preserves_carbon_gradient():
    from gpu_ctsm.biogeochem.diameter import prepare_allometric_allocation
    params=TurnoverParameters(10.,2.,jnp.array([.1,.5,2.]),jnp.array([.2,1.,4.]),.5)
    state=CohortPlantState(10.,POOLS._replace(structural=2.*woody().structural.value))
    def prepare(s):
        return prepare_allometric_allocation(s,HEIGHT,LEAF,WOOD,.6,0.,1.,1.,1.,1.2,.5,
            woody=True,height_mode=3,leaf_mode=2,wood_mode=3)
    def run(gross):
        return carbon_day_stage(state,DailyCarbonState(gross,.02,0.,86400.),
            TARGETS,params,.25,1.,1,False,phase_two=True,prepare_allocation=prepare)
    out=jax.jit(run)(.1)
    assert out.valid and out.state.diameter>10.
    prepared=prepare(state._replace(carbon=out.aging.pools))
    np.testing.assert_allclose(out.state.diameter,prepared.state.diameter,atol=1e-13)
    expected=allocate_phase_two(out.allocation.pools,prepared.targets,out.allocation.remaining)
    np.testing.assert_allclose(carbon_total(out.state.carbon),carbon_total(expected.pools),atol=1e-13)
    np.testing.assert_allclose(out.carbon_residual,0.,atol=1e-12)
    f=lambda gross:carbon_total(run(gross).state.carbon)+run(gross).pending_carbon
    np.testing.assert_allclose(jax.jit(jax.grad(f))(.1),.75,atol=1e-12)


@pytest.mark.parametrize('balance',[.05,2.,10.])
def test_allocation_organ_responses_match_finite_differences(balance):
    def response(b):
        out=allocate_phase_two(POOLS,TARGETS,b)
        return jnp.array([out.pools.leaf.sum(),out.pools.fine_root,out.pools.sapwood,
            out.pools.structural,out.pools.storage,out.remaining])
    numerical=(response(balance+1e-5)-response(balance-1e-5))/(2e-5)
    np.testing.assert_allclose(jax.jit(jax.jacrev(response))(balance),numerical,rtol=1e-8,atol=1e-10)
