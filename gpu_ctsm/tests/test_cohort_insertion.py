"""Native list ordering, full-memory permutation and atomic seed/capacity gates."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.cohorts import (empty_cohort_inventory,cohort_inventory_valid,insert_recruits)
from gpu_ctsm.demography.recruitment import DefaultRecruitment
from gpu_ctsm.demography.seeds import DefaultSeedBank
from gpu_ctsm.state.carbon import CohortPlantState,CohortCarbonPools,DailyCarbonState
from gpu_ctsm.state.phenology import CohortPhenologyState
from gpu_ctsm.biogeochem.turnover import carbon_total

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/cohort_insertion_reference.json').read_text())


def initial_inventory(capacity=6,empty=False,pft_capacity=3,leaf_ages=2):
    count=0 if empty else 3
    identity=jnp.full(capacity,-1,jnp.int32).at[:count].set(jnp.array([1,3,2],jnp.int32)[:count])
    mask=jnp.arange(capacity)<count
    x=jnp.where(mask,identity,0.).astype(jnp.float64)
    extra={'identity':identity,'marker':jnp.repeat((x*1.5)[:,None],2,axis=1)}
    s=empty_cohort_inventory(capacity,leaf_ages,2,extra=extra)
    leaf=jnp.zeros((capacity,leaf_ages)).at[:,0].set(.1*x)
    pools=CohortCarbonPools(leaf,.2*x,.3*x,.4*x,.5*x,jnp.zeros(capacity))
    ph=CohortPhenologyState(jnp.where(mask,2,0).astype(jnp.int32),mask*1.,mask*1.,mask*1.)
    height=jnp.zeros(capacity).at[:count].set(jnp.array([10.,5.,5.])[:count])
    hold=s.memory.respiration._replace(gross=x,maintenance=x*.1,growth=x*.01,net=x*.89,initialized=mask)
    return s._replace(plants=CohortPlantState(jnp.where(mask,height/2.,0.),pools,ph),number=x,age=30.*mask,
        height=height,pft=jnp.where(mask,(identity-1)%pft_capacity,-1),canopy_layer=mask.astype(jnp.int32),
        canopy_trim=.9*mask,crown_damage=mask.astype(jnp.int32),leaf_to_root_ratio=mask*1.,active=mask,
        memory=s.memory._replace(respiration=hold,carbon=DailyCarbonState(x*.01,x*.001,x*.0001,x*100.),
            conductance=x*2.,year_net_uptake=jnp.repeat((-x)[:,None],2,axis=1),net_allocation=pools))


def case_inputs(case,capacity=6):
    old=initial_inventory(capacity,empty=case==1)
    heights=jnp.array([5.,5.,12.])
    if case==1:heights=jnp.array([2.,1.,2.])
    if case==2:heights=jnp.array([1.,2.,3.])
    if case==5:
        old=old._replace(height=old.height.at[:3].set(jnp.array([8.,11.,12.])))
        heights=jnp.array([11.,5.,12.])
    active=jnp.ones(3,bool)
    if case==3:active=active.at[1].set(False)
    if case==4:active=jnp.zeros(3,bool)
    x=jnp.array([1.,2.,3.]);zero=jnp.zeros(3)
    pools=CohortCarbonPools(jnp.stack((.01*x,zero),axis=-1),.02*x,.03*x,.04*x,.05*x,zero)
    ph=CohortPhenologyState(jnp.full(3,2,jnp.int32),jnp.ones(3),jnp.ones(3),jnp.ones(3))
    number=jnp.where(active,x,0.)
    before=DefaultSeedBank(jnp.full((1,3),.02),(.01+carbon_total(pools)*number)[None,:])
    after=before._replace(germinated=jnp.full((1,3),.01))
    recruit=DefaultRecruitment(after,CohortPlantState(jnp.ones(3),pools,ph),number,active,None,zero,jnp.array(True))
    identity=jnp.arange(4,7,dtype=jnp.int32)
    extra={'identity':identity,'marker':jnp.repeat((identity.astype(float)*1.5)[:,None],2,axis=1)}
    return old,before,recruit,heights,extra


def advance(case,capacity=6):
    old,seeds,recruit,height,extra=case_inputs(case,capacity)
    return insert_recruits(old,seeds,recruit,height,2,jnp.array([1.,1.5,2.]),1.,extra=extra)


@pytest.mark.parametrize('case',range(6))
def test_insertion_order_and_creation_fields_match_compiled_native_procedures(case):
    out=jax.jit(lambda:advance(case))();expected=REFERENCE['cases'][case]
    assert out.valid and not out.overflow
    assert int(jnp.sum(out.inventory.active))==expected[1]
    np.testing.assert_array_equal(jnp.where(out.inventory.active,out.inventory.memory.extra['identity'],-1),expected[8:14])
    m=out.inventory.active&out.inventory.isnew
    if jnp.any(m):
        np.testing.assert_array_equal(out.inventory.isnew[m],True)
        np.testing.assert_array_equal(out.inventory.memory.conductance[m],expected[15])
        np.testing.assert_array_equal(out.inventory.memory.year_net_uptake[m],999.)
        np.testing.assert_array_equal(out.inventory.age[m],expected[18])
        np.testing.assert_allclose(out.inventory.canopy_trim[m],expected[19])
        np.testing.assert_array_equal(out.inventory.canopy_layer[m],expected[20])
        np.testing.assert_array_equal(out.inventory.crown_damage[m],expected[21])
        assert not jnp.any(out.inventory.memory.respiration.initialized[m])
        for value in out.inventory.memory.carbon:np.testing.assert_array_equal(value[m],0.)
    assert abs(out.carbon_residual)<1e-10 and abs(out.number_residual)<1e-10


def test_old_memories_follow_identity_and_native_equal_height_ties():
    old,seeds,recruit,height,extra=case_inputs(0)
    out=insert_recruits(old,seeds,recruit,height,2,jnp.ones(3),1.,extra=extra)
    assert out.valid
    indices=np.asarray(out.source_index);old_slots=np.flatnonzero((indices>=0)&(indices<6))
    for slot in old_slots:
        source=int(indices[slot])
        jax.tree.map(lambda a,b:np.testing.assert_array_equal(a[slot],b[source]),out.inventory,old)
    np.testing.assert_array_equal(out.inventory.memory.extra['identity'],[6,1,5,4,3,2])


def test_overflow_or_failed_budget_restores_every_cohort_field_and_prewithdrawal_seeds():
    old,seeds,recruit,height,extra=case_inputs(0,capacity=4)
    out=insert_recruits(old,seeds,recruit,height,2,jnp.ones(3),1.,extra=extra)
    assert out.overflow and not out.valid and out.inserted==0
    jax.tree.map(np.testing.assert_array_equal,out.inventory,old)
    jax.tree.map(np.testing.assert_array_equal,out.seeds,seeds)
    for a,b in zip(jax.tree.leaves(out.inventory),jax.tree.leaves(old)):assert a.dtype==b.dtype
    old,seeds,recruit,height,extra=case_inputs(0)
    out=insert_recruits(old,seeds,recruit._replace(valid=False),height,2,jnp.ones(3),1.,extra=extra)
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,old)
    jax.tree.map(np.testing.assert_array_equal,out.seeds,seeds)


def test_native_followup_sort_restores_crossed_old_heights_and_missing_memories_are_rejected():
    old,seeds,recruit,height,extra=case_inputs(0)
    bad=old._replace(height=old.height.at[1].set(11.))
    assert not cohort_inventory_valid(bad,3)
    out=insert_recruits(bad,seeds,recruit,height,2,jnp.ones(3),1.,extra=extra)
    assert out.valid and cohort_inventory_valid(out.inventory,3)
    with pytest.raises(ValueError,match='memory structure'):
        insert_recruits(old,seeds,recruit,height,2,jnp.ones(3),1.)


def test_real_allometric_recruits_and_insertion_gradient():
    from test_recruitment import run
    old=initial_inventory(5,empty=True,pft_capacity=2,leaf_ages=3)
    seeds=DefaultSeedBank(jnp.array([[.1,.2]]),jnp.array([[.01,.02]]))
    def response(h):
        recruit=run(jnp.array([h,2.]))
        extra={'identity':jnp.array([1,2],jnp.int32),'marker':jnp.zeros((2,2))}
        return insert_recruits(old,seeds,recruit,jnp.array([h,2.]),1,jnp.ones(2),1.,extra=extra)
    out=jax.jit(response)(1.)
    assert out.valid and out.inserted==2
    value=lambda h:jnp.sum(response(h).inventory.number)
    derivative=jax.jit(jax.grad(value))(1.);epsilon=1e-4
    np.testing.assert_allclose(derivative,(value(1.+epsilon)-value(1.-epsilon))/(2*epsilon),rtol=2e-7)
    assert derivative<0.
