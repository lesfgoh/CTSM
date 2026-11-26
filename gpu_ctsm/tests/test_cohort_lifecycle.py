import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.demography.lifecycle import cohort_lifecycle
from gpu_ctsm.demography.fusion import FusionExtra
from gpu_ctsm.biogeochem.litter import cold_fragmenting_litter,litter_total
from gpu_ctsm.state.litter import TissueLitterParameters
from test_cohort_insertion import case_inputs
from test_fusion import analytic_geometry


def mapping(s):
    n=s.active.size
    return (jnp.tile(jnp.array([.2,.3,.5]),(n,1)),
        TissueLitterParameters(jnp.ones(n,bool),jnp.full(n,.7),
            jnp.tile(jnp.array([.4,.35,.25]),(n,1)),jnp.tile(jnp.array([.3,.4,.3]),(n,1)),
            jnp.tile(jnp.array([.1,.2,.3,.4]),(n,1))))


def extra(a,b,p,geometry):
    return FusionExtra({'identity':a.memory.extra['identity'],'marker':
        (a.number*a.memory.extra['marker']+b.number*b.memory.extra['marker'])/p.number},jnp.array(True))


def run(old=None,litter=None):
    initial,seeds,recruitment,height,recruit_extra=case_inputs(0)
    if old is None:
        initial=initial._replace(pft=jnp.where(initial.active,0,-1).astype(jnp.int32),
            memory=initial.memory._replace(carbon=initial.memory.carbon._replace(elapsed=initial.active*1000.)))
    else:initial=old
    litter=cold_fragmenting_litter(3) if litter is None else litter
    return cohort_lifecycle(initial,seeds,litter,recruitment,height,jnp.ones(3,jnp.int32),
        jnp.ones(3),1.,analytic_geometry,mapping,size_tolerance=.3,age_tolerance=.4,
        max_cohorts=6,nclmax=2,max_fusion_passes=1,recruit_extra=recruit_extra,extra_fusion=extra)


def test_recruitment_and_fusion_commit_cohorts_seeds_and_litter_together():
    out=jax.jit(lambda:run())()
    assert out.valid and out.fusion.fusions==1 and out.insertion.inserted==3
    assert jnp.sum(out.inventory.active)==5
    assert abs(out.carbon_residual)<1e-12
    assert litter_total(out.litter)==0.


def test_zero_count_and_depleted_old_cohorts_reach_native_termination_consumers():
    initial,_,_,_,_=case_inputs(0)
    s=initial._replace(number=initial.number.at[0].set(0.),plants=initial.plants._replace(
        carbon=initial.plants.carbon._replace(storage=initial.plants.carbon.storage.at[1].set(-.01))))
    stock=jax.tree.map(lambda x:x+1.,cold_fragmenting_litter(3))
    out=jax.jit(lambda s:run(s,stock))(s)
    assert out.valid
    assert jnp.sum(out.level_one.decision.terminate)==1
    assert jnp.sum(out.level_two.decision.terminate)==1
    assert jnp.sum(out.inventory.active)==4
    assert litter_total(out.litter)>litter_total(stock)
    assert abs(out.carbon_residual)<1e-12


def test_late_mapping_failure_rolls_back_seed_debit_and_earlier_litter_addition():
    initial,seeds,recruitment,height,recruit_extra=case_inputs(0)
    initial=initial._replace(number=initial.number.at[0].set(0.),plants=initial.plants._replace(
        carbon=initial.plants.carbon._replace(storage=initial.plants.carbon.storage.at[1].set(-.01))))
    stock=jax.tree.map(lambda x:x+1.,cold_fragmenting_litter(3))
    def bad(s):
        roots,tissue=mapping(s)
        depleted=jnp.any(s.active&(s.number==0.))
        return roots*jnp.where(depleted,1.,.5),tissue
    out=cohort_lifecycle(initial,seeds,stock,recruitment,height,jnp.ones(3,jnp.int32),
        jnp.ones(3),1.,analytic_geometry,bad,size_tolerance=.3,age_tolerance=.4,
        max_cohorts=6,nclmax=2,max_fusion_passes=1,recruit_extra=recruit_extra,extra_fusion=extra)
    assert out.insertion.valid and out.level_one.valid and not out.level_two.valid
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,initial)
    jax.tree.map(np.testing.assert_array_equal,out.seeds,seeds)
    jax.tree.map(np.testing.assert_array_equal,out.litter,stock)
