"""Source phase-three integration, failure semantics and conditional gradients."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.allometry import HeightParameters,LeafParameters
from gpu_ctsm.biogeochem.woody_allometry import WoodyParameters
from gpu_ctsm.biogeochem.growth import (GrowthAllometry,ReproductionParameters,growth_targets,
    reproductive_fraction,allocate_phase_three)
from gpu_ctsm.biogeochem.turnover import carbon_total
from gpu_ctsm.state.carbon import CohortCarbonPools,CohortPlantState

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/growth_reference.json').read_text())
ALL=GrowthAllometry(HeightParameters(1.1,.6,0.,30.),LeafParameters(.1,.8,.2,.6,2.,.02,30.),
    WoodyParameters(.07,.98,.5,.93,.7,.3,10.,.1),.6,0.,1.,1.,1.,1.2,.5)
REPRO=ReproductionParameters(.1,.2,10.,.02,-2.)


def case(i):
    p=ALL
    modes=dict(height_mode=3,leaf_mode=2,wood_mode=3,sapwood_mode=1,regeneration_model=1)
    if i==3:
        p=p._replace(stem_elongation=.5,leaf_elongation=.8,root_elongation=.4)
        modes['sapwood_mode']=2
    if i==4:modes['regeneration_model']=2
    if i==7:modes.update(wood_mode=5,sapwood_mode=2)
    if i==11:
        p=p._replace(woody=p.woody._replace(p2=0.))
        modes.update(leaf_mode=3,wood_mode=2,sapwood_mode=2)
    if i in (13,14,15):modes['wood_mode']={13:1,14:2,15:4}[i]
    if i==16:
        modes.update(root_mode=2,storage_mode=2)
        p=p._replace(crown_reduction=.25,leaf_elongation=.8,root_elongation=.4,stem_elongation=.5)
    if i==17:
        modes['regeneration_model']=3
        p=p._replace(height=p.height._replace(maximum_diameter=14.),leaf=p.leaf._replace(maximum_diameter=14.))
    d=40. if i==11 else 12. if i==6 else 9. if i==5 else 10.
    t=growth_targets(d,p,**{k:v for k,v in modes.items() if k!='regeneration_model'}).mass
    state=CohortPlantState(d,CohortCarbonPools(t[0]*jnp.array([.3,.4,.3]),t[1],t[2],t[4],t[3],.02))
    if i in (2,12):state=state._replace(carbon=state.carbon._replace(leaf=state.carbon.leaf+1./3.,fine_root=state.carbon.fine_root+1.))
    if i==12:state=state._replace(carbon=state.carbon._replace(sapwood=state.carbon.sapwood+1.,
        storage=state.carbon.storage+1.,structural=state.carbon.structural+1.))
    b=10. if i==1 else 1e-10 if i==10 else .1
    status=1 if i==8 else 3 if i==9 else 2
    return state,p,b,status,modes


@pytest.mark.parametrize('i',range(18))
def test_source_phase_three_pools_diameter_masks_and_attempts(i):
    state,p,b,status,modes=case(i)
    out=jax.jit(lambda s,bal:allocate_phase_three(s,p,REPRO,bal,status,
        hydraulic_dormant=i==8,**modes))(state,b)
    assert out.valid and not out.exhausted
    v=out.state.carbon
    values=[v.leaf.sum(),v.fine_root,v.sapwood,v.storage,v.reproduction,v.structural,
        out.state.diameter,out.remaining,out.attempts,*out.grow,v.leaf[0]]
    np.testing.assert_allclose(values,REFERENCE['phase_three'][i],rtol=1e-12,atol=2e-13)
    np.testing.assert_allclose(carbon_total(v)+out.remaining,carbon_total(state.carbon)+b,atol=1e-12)
    np.testing.assert_allclose(v.leaf[1:],state.carbon.leaf[1:],atol=0.)
    assert out.attempts==out.accepted_steps+out.rejected_steps
    if i==1:assert out.rejected_steps>0 and out.accepted_steps>1
    if i in (8,9):assert out.attempts==0 and v.storage==state.carbon.storage+b
    if i==10:assert out.remaining==b and out.attempts==0
    if i==11:
        assert out.state.diameter==state.diameter
        np.testing.assert_allclose(v.reproduction,state.carbon.reproduction+b,atol=1e-13)


@pytest.mark.parametrize('i',[0,1,2,3,4,7,8,11,13,14,15,16,17])
def test_growth_carbon_and_geometry_gradients_match_finite_differences(i):
    state,p,b,status,modes=case(i)
    def response(balance):
        out=allocate_phase_three(state,p,REPRO,balance,status,hydraulic_dormant=i==8,**modes)
        q=out.state.carbon
        return jnp.array([out.state.diameter,q.leaf.sum(),q.fine_root,q.sapwood,q.storage,
            q.reproduction,q.structural,out.remaining])
    f=jax.jit(response);eps=1e-5
    numerical=(f(b+eps)-f(b-eps))/(2*eps)
    np.testing.assert_allclose(jax.jit(jax.jacrev(response))(b),numerical,atol=1e-8,rtol=1e-6)


def test_growth_failure_and_preconditions_do_not_consume_carbon():
    state,p,_,status,modes=case(0)
    truncated=allocate_phase_three(state,p,REPRO,10.,status,max_attempts=1,**modes)
    assert not truncated.valid and truncated.exhausted and truncated.remaining==10.
    np.testing.assert_allclose(carbon_total(truncated.state.carbon),carbon_total(state.carbon),atol=0.)
    failed=jax.jit(lambda b:allocate_phase_three(state,p,REPRO,b,status,**modes))(100.)
    assert REFERENCE['source_failure']['returncode']!=0
    assert not failed.valid and failed.attempts==REFERENCE['source_failure']['max_substeps']+1 and failed.remaining==100.
    np.testing.assert_allclose(carbon_total(failed.state.carbon),carbon_total(state.carbon),atol=0.)
    deficient=state._replace(carbon=state.carbon._replace(storage=0.))
    assert not allocate_phase_three(deficient,p,REPRO,.1,status,**modes).valid
    assert not allocate_phase_three(state,p,REPRO,-.1,status,**modes).valid
    assert not allocate_phase_three(state,p,REPRO,.1,2.5,**modes).valid


def test_reproduction_threshold_logistic_and_exact_tree_boundary():
    d=jnp.array([9.,10.,11.])
    f,valid=reproductive_fraction(d,30.,REPRO)
    np.testing.assert_allclose(f,[.1,.1,.3]);assert jnp.all(valid)
    f,valid=reproductive_fraction(d,30.,REPRO,regeneration_model=2)
    np.testing.assert_allclose(f,.1/(1.+np.exp(-(-2.+.2*np.asarray(d)))));assert jnp.all(valid)
    assert not reproductive_fraction(10.,15.,REPRO,regeneration_model=2)[1]
    np.testing.assert_allclose(reproductive_fraction(11.,14.,REPRO,regeneration_model=3)[0],.3)


def test_masked_growth_batches_and_parameter_gradients():
    state,p,b,status,modes=case(0)
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.full_like(jnp.asarray(x),jnp.nan))),state)
    masked_p=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.full_like(jnp.asarray(x),jnp.nan))),p)
    masked_r=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.full_like(jnp.asarray(x),jnp.nan))),REPRO)
    out=jax.jit(lambda s,bal:allocate_phase_three(s,masked_p,masked_r,bal,
        jnp.array([2.,jnp.nan]),active=jnp.array([True,False]),**modes))(batch,jnp.array([b,jnp.nan]))
    assert jnp.all(out.valid)
    assert out.state.diameter[1]==0. and out.remaining[1]==0. and out.attempts[1]==0
    np.testing.assert_array_equal(out.state.carbon.leaf[1],0.)
    def response(seed):
        r=REPRO._replace(seed_allocation=seed)
        return allocate_phase_three(state,p,r,b,status,**modes).state.carbon.reproduction
    np.testing.assert_allclose(jax.jit(jax.grad(response))(.1),
        (response(.10001)-response(.09999))/.00002,rtol=1e-7,atol=1e-10)


def test_source_ordered_daily_growth_and_carbon_trait_gradient():
    from gpu_ctsm.biogeochem.diameter import prepare_allometric_allocation
    from gpu_ctsm.biogeochem.turnover import TurnoverParameters
    from gpu_ctsm.driver.carbon_day import carbon_day_stage
    from gpu_ctsm.state.carbon import DailyCarbonState
    state,p,_,_,modes=case(0)
    turnover=TurnoverParameters(10.,2.,jnp.array([.1,.5,2.]),jnp.array([.2,1.,4.]),.5)
    def prepare(s):
        return prepare_allometric_allocation(s,p.height,p.leaf,p.woody,p.canopy_trim,
            p.crown_reduction,p.leaf_elongation,p.root_elongation,p.stem_elongation,p.root_to_leaf,
            p.storage_cushion,woody=True,height_mode=3,leaf_mode=2,wood_mode=3)
    def grow(s,b):return allocate_phase_three(s,p,REPRO,b,2,**modes)
    def run(gross):
        return carbon_day_stage(state,DailyCarbonState(gross,.01,0.,86400.),prepare(state).targets,
            turnover,.25,1.,1,False,phase_two=True,prepare_allocation=prepare,growth_allocation=grow)
    out=jax.jit(run)(.2)
    assert out.valid and out.growth_allocation.valid and out.state.diameter>state.diameter
    assert out.pending_carbon==0. and out.growth_allocation.attempts>0
    np.testing.assert_allclose(out.carbon_residual,0.,atol=1e-12)
    np.testing.assert_allclose(carbon_total(out.state.carbon)+carbon_total(out.turnover.litter),
        carbon_total(state.carbon)+out.budget.net,atol=1e-12)
    f=lambda gross:run(gross).state.diameter
    np.testing.assert_allclose(jax.jit(jax.grad(f))(.2),(f(.20001)-f(.19999))/.00002,rtol=1e-6,atol=1e-9)


def test_independent_batch_failure_preserves_failed_member_and_successful_member_gradient():
    state,p,_,status,modes=case(0)
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.asarray(x))),state)
    run=jax.jit(lambda b:allocate_phase_three(batch,p,REPRO,b,status,**modes))
    out=run(jnp.array([100.,.1]))
    np.testing.assert_array_equal(out.valid,[False,True])
    np.testing.assert_array_equal(out.exhausted,[True,False])
    assert out.remaining[0]==100. and out.state.diameter[0]==state.diameter
    assert out.state.diameter[1]>state.diameter and out.remaining[1]==0.
    f=lambda b:allocate_phase_three(batch,p,REPRO,b,status,**modes).state.diameter[1]
    gradient=jax.jit(jax.grad(f))(jnp.array([100.,.1]))
    assert gradient[0]==0. and jnp.isfinite(gradient[1]) and gradient[1]>0.
