import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.cohorts import empty_cohort_inventory
from gpu_ctsm.demography.termination import terminate_cohorts
from gpu_ctsm.state.carbon import CohortCarbonPools,CohortPlantState
from gpu_ctsm.state.phenology import CohortPhenologyState
from gpu_ctsm.state.litter import TissueLitterParameters
from gpu_ctsm.biogeochem.litter import cold_fragmenting_litter,litter_total

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/termination_reference.json').read_text())


def inputs(case):
    old=empty_cohort_inventory(1,1,2)
    mass=case['mass']
    pools=CohortCarbonPools(jnp.array([[mass[0]]]),*(jnp.array([x]) for x in mass[1:]))
    ph=CohortPhenologyState(jnp.array([2],jnp.int32),jnp.ones(1),jnp.ones(1),jnp.ones(1))
    hold=old.memory.respiration._replace(initialized=jnp.array([not case['isnew']]))
    old=old._replace(plants=CohortPlantState(jnp.array([case['diameter']]),pools,ph),
        number=jnp.array([case['number']]),height=jnp.array([2.]),pft=jnp.array([0],jnp.int32),
        canopy_layer=jnp.array([case['canopy_layer']],jnp.int32),canopy_trim=jnp.array([.8]),
        crown_damage=jnp.array([1],jnp.int32),leaf_to_root_ratio=jnp.ones(1),active=jnp.ones(1,bool),
        isnew=jnp.array([case['isnew']]),memory=old.memory._replace(respiration=hold))
    tissue=TissueLitterParameters(jnp.array([bool(case['woody'])]),jnp.array([.7]),
        jnp.array([[.4,.35,.25]]),jnp.array([[.3,.4,.3]]),jnp.array([[.1,.2,.3,.4]]))
    litter=jax.tree.map(lambda x:x+1.,cold_fragmenting_litter(3))
    return old,litter,jnp.array([[.2,.3,.5]]),tissue


def run(case,old=None,litter=None,roots=None):
    initial,stock,root,tissue=inputs(case)
    return terminate_cohorts(initial if old is None else old,stock if litter is None else litter,
        root if roots is None else roots,tissue,case['area'],level=case['level'],nclmax=2,pft_capacity=1)


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_native_decisions_and_complete_litter_partition_match_compiled_source(case):
    out=jax.jit(lambda:run(case))()
    assert out.valid
    expected=case['expected']
    assert int(out.decision.terminate[0])==expected[0] and int(out.decision.kind[0])==expected[1]
    flat=jnp.concatenate([jnp.ravel(x) for x in out.addition.pools])
    np.testing.assert_allclose(flat,expected[2:],rtol=2e-13,atol=1e-25)
    assert bool(out.inventory.active[0])==(not bool(expected[0]))
    assert abs(out.carbon_residual)<1e-10
    if expected[0]:np.testing.assert_array_equal(out.removed_number,[case['number']])
    if case['mass'][4]<0.:
        assert jnp.all(out.addition.pools.root<0.)


def test_bad_root_mapping_or_insufficient_litter_stock_restores_all_stores():
    case=REFERENCE['cases'][11];old,litter,roots,_=inputs(case)
    out=run(case,roots=roots*.5)
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,old)
    jax.tree.map(np.testing.assert_array_equal,out.litter,litter)
    # Negative source storage is retained as a signed root debit. Without a
    # sufficient existing root-litter balance, no partial deletion is accepted.
    empty=cold_fragmenting_litter(3)
    out=run(case,litter=empty)
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,old)
    jax.tree.map(np.testing.assert_array_equal,out.litter,empty)


def test_immediate_termination_mass_gradient_matches_source_inventory():
    case=REFERENCE['cases'][8];old,_,_,_=inputs(case)
    def value(number):return litter_total(run(case,old=old._replace(number=jnp.atleast_1d(number))).litter)
    derivative=jax.jit(jax.grad(value))(.03);epsilon=1e-4
    np.testing.assert_allclose(derivative,(value(.03+epsilon)-value(.03-epsilon))/(2*epsilon),rtol=1e-9)
    np.testing.assert_allclose(derivative,sum(case['mass']),rtol=1e-13)


def test_inactive_nonlinear_payloads_do_not_create_litter_or_carbon():
    case=REFERENCE['cases'][0];old,litter,roots,_=inputs(case)
    def poison(x):return jnp.full_like(x,jnp.nan) if jnp.issubdtype(x.dtype,jnp.floating) else x
    old=jax.tree.map(poison,old)._replace(active=jnp.zeros(1,bool))
    out=jax.jit(lambda s:run(case,old=s))(old)
    assert out.valid and not jnp.any(out.decision.terminate)
    jax.tree.map(np.testing.assert_array_equal,out.litter,litter)
    assert out.addition.source==0.


def test_termination_compacts_all_surviving_new_and_established_memories_together():
    from test_cohort_insertion import advance
    inserted=advance(0)
    old=inserted.inventory
    old=old._replace(canopy_layer=old.canopy_layer.at[1].set(3).at[3].set(3))
    n=old.active.size
    tissue=TissueLitterParameters(jnp.ones(n,bool),jnp.full(n,.7),
        jnp.tile(jnp.array([.4,.35,.25]),(n,1)),jnp.tile(jnp.array([.3,.4,.3]),(n,1)),
        jnp.tile(jnp.array([.1,.2,.3,.4]),(n,1)))
    out=jax.jit(lambda s:terminate_cohorts(s,cold_fragmenting_litter(3),
        jnp.tile(jnp.array([.2,.3,.5]),(n,1)),tissue,1.,level=3,nclmax=2,pft_capacity=3))(old)
    assert inserted.valid and out.valid
    assert jnp.sum(out.inventory.active)==4
    for row,index in enumerate(np.asarray(out.source_index)):
        if index>=0:
            jax.tree.map(lambda a,b:np.testing.assert_array_equal(a[row],b[index]),out.inventory,old)
    np.testing.assert_array_equal(out.inventory.memory.extra['identity'][:4],[6,5,3,2])


@pytest.mark.parametrize('condition',['zero_count','depleted_storage'])
def test_native_insertion_then_level_one_then_level_two_preserves_pending_old_death(condition):
    from test_cohort_insertion import case_inputs
    from gpu_ctsm.demography.cohorts import insert_recruits
    old,seeds,recruit,height,extra=case_inputs(0)
    if condition=='zero_count':old=old._replace(number=old.number.at[0].set(0.))
    else:old=old._replace(plants=old.plants._replace(carbon=old.plants.carbon._replace(
        storage=old.plants.carbon.storage.at[0].set(-.3))))
    inserted=insert_recruits(old,seeds,recruit,height,2,jnp.ones(3),1.,extra=extra)
    assert inserted.valid
    n=old.active.size
    tissue=TissueLitterParameters(jnp.ones(n,bool),jnp.full(n,.7),
        jnp.tile(jnp.array([.4,.35,.25]),(n,1)),jnp.tile(jnp.array([.3,.4,.3]),(n,1)),
        jnp.tile(jnp.array([.1,.2,.3,.4]),(n,1)))
    roots=jnp.tile(jnp.array([.2,.3,.5]),(n,1))
    litter=jax.tree.map(lambda x:x+1.,cold_fragmenting_litter(3))
    first=terminate_cohorts(inserted.inventory,litter,roots,tissue,1.,level=1,nclmax=2,pft_capacity=3)
    assert first.valid
    second=terminate_cohorts(first.inventory,first.litter,roots,tissue,1.,level=2,nclmax=2,pft_capacity=3)
    assert second.valid
    assert jnp.sum(second.inventory.active)==5
    assert not jnp.any(second.inventory.active&(second.inventory.memory.extra['identity']==1))
    assert abs(first.carbon_residual)+abs(second.carbon_residual)<1e-10
