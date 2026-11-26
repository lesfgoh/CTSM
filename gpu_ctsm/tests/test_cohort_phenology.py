import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.state.phenology import CohortPhenologyState
from gpu_ctsm.state.carbon import CohortCarbonPools
from gpu_ctsm.biogeochem.cohort_phenology import CohortPhenologyParameters,SitePhenologyDrivers,cohort_phenology_step
from gpu_ctsm.biogeochem.growth import GrowthTargets,growth_targets
from gpu_ctsm.biogeochem.turnover import carbon_total
from test_growth import case as growth_case

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/leaf_onoff_reference.json').read_text())


def flatten(p):return jnp.concatenate((p.leaf,jnp.array([p.fine_root,p.sapwood,p.structural,p.storage])))


def setup(c):
    pools=CohortCarbonPools(jnp.array(c['leaf']),c['root'],c['sapwood'],c['structural'],c['storage'],.4)
    state=CohortPhenologyState(jnp.asarray(c['status'],jnp.int32),1.,1.,1.)
    p=CohortPhenologyParameters(jnp.asarray(c['habit'],jnp.int32),c['woody'],c['cold_size'],c['root_drop'],c['stem_drop'],c['flush_param'])
    site=SitePhenologyDrivers(jnp.asarray(c['cold_status'],jnp.int32),jnp.asarray(c['drought_status'],jnp.int32),c['elongation'])
    return pools,state,p,site


def controlled_targets(c):
    t=c['targets'];mass=jnp.array([t[0],t[1],t[2],0.,t[3]])
    return lambda d,el,er,es,active:GrowthTargets(mass,jnp.zeros_like(mass),jnp.asarray(True))


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_cohort_decisions_deficits_and_sequential_pool_transfers(c):
    pools,state,p,site=setup(c)
    out=jax.jit(lambda pools:cohort_phenology_step(state,pools,c['diameter'],p,site,controlled_targets(c)))(pools)
    assert out.valid
    plan=out.plan;new=plan.state
    actual=jnp.concatenate((jnp.array([new.status,new.leaf_elongation,new.root_elongation,new.stem_elongation,
        plan.flushing,plan.shedding,plan.storage_fraction]),plan.deficits,plan.drop_fraction,
        flatten(out.fluxes.pools),flatten(out.fluxes.litter),flatten(out.fluxes.net_allocation)))
    np.testing.assert_allclose(actual,c['expected'],rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(carbon_total(out.fluxes.pools)+carbon_total(out.fluxes.litter),carbon_total(pools),atol=1e-12)
    if plan.flushing:assert out.fluxes.pools.storage>=.1*pools.storage-1e-12


def test_real_allometry_elongation_feedback_and_conditional_ad():
    plant,allometry,_,_,modes=growth_case(0)
    modes={k:v for k,v in modes.items() if k!='regeneration_model'}
    state=CohortPhenologyState(jnp.array(2),1.,1.,1.)
    p=CohortPhenologyParameters(jnp.array(4),True,.5,.5,0.,1.)
    def targets(d,el,er,es,active):
        return growth_targets(d,allometry._replace(leaf_elongation=el,root_elongation=er,stem_elongation=es),active=active,**modes)
    def run(el):
        return cohort_phenology_step(state,plant.carbon,plant.diameter,p,
            SitePhenologyDrivers(jnp.array(2),jnp.array(4),el),targets)
    out=jax.jit(run)(.5)
    assert out.valid and out.plan.state.status==3
    np.testing.assert_allclose(jnp.sum(out.fluxes.pools.leaf),out.plan.targets[0],rtol=1e-12)
    np.testing.assert_allclose(out.fluxes.pools.fine_root,out.plan.targets[1],rtol=1e-12)
    f=lambda el:jnp.sum(run(el).fluxes.pools.leaf)
    eps=1e-5
    np.testing.assert_allclose(jax.grad(f)(.5),(f(.5+eps)-f(.5-eps))/(2*eps),rtol=1e-10)
    assert jax.grad(f)(.5)>0.


def test_mixed_woody_grass_batch_and_inactive_payloads():
    c=REFERENCE['cases'][0];pools,state,p,site=setup(c)
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.asarray(x),jnp.full_like(jnp.asarray(x),jnp.nan))),pools)
    state=CohortPhenologyState(jnp.array([1,1,-99]),jnp.ones(3),jnp.ones(3),jnp.ones(3))
    p=CohortPhenologyParameters(jnp.array([2,2,-99]),jnp.array([True,False,False]),.5,.5,.8,1.)
    site=SitePhenologyDrivers(jnp.array([2,2,-99]),jnp.array([2,2,-99]),jnp.array([1.,1.,jnp.nan]))
    out=jax.jit(lambda pools:cohort_phenology_step(state,pools,jnp.array([10.,10.,jnp.nan]),p,site,
        controlled_targets(c),active=jnp.array([True,True,False])))(batch)
    assert jnp.all(out.valid)
    assert out.fluxes.pools.sapwood[0]==pools.sapwood
    assert out.fluxes.pools.sapwood[1]>pools.sapwood
    assert out.fluxes.transferred[2]==0. and out.plan.state.status[2]==0


def test_invalid_status_habit_and_target_proposals_remain_invalid():
    c=REFERENCE['cases'][0];pools,state,p,site=setup(c)
    target=controlled_targets(c)
    assert not cohort_phenology_step(state._replace(status=jnp.array(7)),pools,10.,p,site,target).valid
    assert not cohort_phenology_step(state,pools,10.,p._replace(habit=jnp.array(7)),site,target).valid
    assert not cohort_phenology_step(state,pools,10.,p,site._replace(elongation=1.1),target).valid
    invalid=lambda d,el,er,es,active:GrowthTargets(jnp.full(5,jnp.nan),jnp.zeros(5),False)
    assert not cohort_phenology_step(state,pools,10.,p,site,invalid).valid
    with pytest.raises(ValueError,match='integer'):
        cohort_phenology_step(state._replace(status=2.),pools,10.,p,site,target)


def test_daily_allocation_uses_and_preserves_status_and_elongated_targets():
    from gpu_ctsm.driver.carbon_day import carbon_day_stage
    from gpu_ctsm.biogeochem.diameter import prepare_allometric_allocation
    from gpu_ctsm.biogeochem.growth import allocate_phase_three
    from gpu_ctsm.state.carbon import DailyCarbonState
    from test_growth import REPRO
    from test_vegetation import PARAMS
    plant,p,_,_,modes=growth_case(0)
    modes={k:v for k,v in modes.items() if k!='regeneration_model'}
    plant=plant._replace(phenology=CohortPhenologyState(jnp.array(2),1.,1.,1.))
    params=CohortPhenologyParameters(jnp.array(4),True,.5,.5,0.,1.)
    def controller(site):
        def update(s):
            def targets(d,el,er,es,active):
                return growth_targets(d,p._replace(leaf_elongation=el,root_elongation=er,
                    stem_elongation=es),active=active,**modes)
            return cohort_phenology_step(s.phenology,s.carbon,s.diameter,params,site,targets)
        return update
    def prepare(s):
        ph=s.phenology
        return prepare_allometric_allocation(s,p.height,p.leaf,p.woody,p.canopy_trim,p.crown_reduction,
            ph.leaf_elongation,ph.root_elongation,ph.stem_elongation,p.root_to_leaf,p.storage_cushion,
            woody=True,**modes)
    def grow(s,b):
        ph=s.phenology
        return allocate_phase_three(s,p._replace(leaf_elongation=ph.leaf_elongation,
            root_elongation=ph.root_elongation,stem_elongation=ph.stem_elongation),REPRO,b,ph.status,**modes)
    def advance(s,site):
        return carbon_day_stage(s,DailyCarbonState(.1,.02,0.,86400.),prepare(s).targets,PARAMS,.25,1.,1,False,
            phase_two=True,prepare_allocation=prepare,growth_allocation=grow,
            deciduous=True,cohort_phenology=controller(site))
    shed=SitePhenologyDrivers(jnp.array(2),jnp.array(4),.5)
    first=jax.jit(lambda s:advance(s,shed))(plant)
    assert first.valid and first.cohort_phenology.valid
    assert first.state.phenology.status==3 and first.state.phenology.leaf_elongation==.5
    assert jnp.sum(first.state.carbon.leaf)<jnp.sum(plant.carbon.leaf)
    assert not jnp.any(first.growth_allocation.grow)
    assert first.state.diameter==plant.diameter
    flush=SitePhenologyDrivers(jnp.array(2),jnp.array(2),1.)
    second=jax.jit(lambda s:advance(s,flush))(first.state)
    assert second.valid and second.state.phenology.status==2
    assert second.state.phenology.leaf_elongation==1.
    assert second.phenology.transferred>0.
    assert jnp.sum(second.state.carbon.leaf)>jnp.sum(first.state.carbon.leaf)
    residual=carbon_total(second.state.carbon)-carbon_total(plant.carbon)
    for day in (first,second):residual=residual+carbon_total(day.total_litter)+day.pending_carbon-day.budget.net
    np.testing.assert_allclose(residual,0.,atol=1e-10)
