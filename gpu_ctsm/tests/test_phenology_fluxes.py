import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.phenology_fluxes import PhenologyEvent,PhenologyInputs,apply_phenology,phenology_transfer
from gpu_ctsm.biogeochem.turnover import carbon_total
from gpu_ctsm.biogeochem.allocation import allocate_phase_one
from gpu_ctsm.driver.carbon_day import carbon_day_stage
from gpu_ctsm.state.carbon import CohortPlantState,DailyCarbonState
from test_vegetation import POOLS,PARAMS,targets
from test_herbivory import INPUT as GRAZING

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/phenology_flux_reference.json').read_text())


def flatten(p):return jnp.concatenate((p.leaf,jnp.array([p.fine_root,p.sapwood,p.structural,p.storage])))


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_drop_flush_sequential_storage_and_additive_receipts(case):
    inputs=PhenologyInputs(tuple(PhenologyEvent(**e) for e in case['events']),case['woody'])
    out=jax.jit(lambda p:apply_phenology(p,inputs))(POOLS._replace(storage=4.))
    actual=jnp.concatenate((flatten(out.pools),flatten(out.litter),flatten(out.net_allocation)))
    np.testing.assert_allclose(actual,case['expected'],rtol=1e-13,atol=1e-14)
    assert bool(out.valid)==all(e['fraction']<=1. for e in case['events'])
    assert abs(out.residual)<1e-10
    assert abs(carbon_total(out.net_allocation))<1e-12


def test_phenology_padding_batch_and_storage_gradient():
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.full_like(jnp.asarray(x),jnp.nan))),POOLS)
    inputs=PhenologyInputs((PhenologyEvent('drop','leaf',jnp.array([.2,jnp.nan])),
        PhenologyEvent('flush','fine_root',jnp.array([.3,jnp.nan]))),jnp.array([True,True]))
    out=jax.jit(lambda p:apply_phenology(p,inputs,active=jnp.array([True,False])))(batch)
    assert jnp.all(out.valid)
    assert out.transferred[1]==0. and carbon_total(out.litter)[1]==0.
    def f(storage):
        inputs=PhenologyInputs((PhenologyEvent('flush','leaf',.25),PhenologyEvent('flush','fine_root',.5)))
        return apply_phenology(POOLS._replace(storage=storage),inputs).pools.fine_root
    np.testing.assert_allclose(jax.grad(f)(4.),.375,rtol=1e-13)
    eps=1e-5
    np.testing.assert_allclose(jax.grad(f)(4.),(f(4.+eps)-f(4.-eps))/(2*eps),rtol=1e-10)


def test_woody_organ_guards_and_invalid_intermediate_cannot_be_repaired():
    assert not phenology_transfer(POOLS,.1,organ='sapwood',action='drop',woody=True).valid
    assert not phenology_transfer(POOLS,.1,organ='structural',action='flush',woody=True).valid
    assert phenology_transfer(POOLS,.1,organ='structural',action='flush',woody=False).valid
    invalid=PhenologyInputs((PhenologyEvent('flush','leaf',1.2),PhenologyEvent('drop','leaf',0.)))
    out=apply_phenology(POOLS,invalid)
    assert not out.valid and out.pools.storage<0.
    with pytest.raises(ValueError,match='organ'):phenology_transfer(POOLS,.1,organ='reproduction',action='drop')
    with pytest.raises(ValueError,match='action'):phenology_transfer(POOLS,.1,organ='leaf',action='unknown')


def test_per_event_gate_holds_woody_cohorts_during_grass_stem_drop():
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.asarray(x))),POOLS)
    inputs=PhenologyInputs((PhenologyEvent('drop','sapwood',jnp.array([jnp.nan,.2]),
        jnp.array([False,True])),),woody=jnp.array([True,False]))
    out=jax.jit(lambda p:apply_phenology(p,inputs))(batch)
    assert jnp.all(out.valid)
    jax.tree.map(lambda actual,expected:np.testing.assert_array_equal(actual[0],expected),out.pools,POOLS)
    assert out.pools.sapwood[1]==.8*POOLS.sapwood
    assert out.litter.sapwood[0]==0. and out.litter.sapwood[1]==.2*POOLS.sapwood


def test_daily_phenology_before_budget_grazing_and_combined_turnover_allocation():
    state=CohortPlantState(10.,POOLS);buffer=DailyCarbonState(.1,.02,0.,86400.)
    def run(drop):
        phenology=PhenologyInputs((PhenologyEvent('drop','leaf',drop),
            PhenologyEvent('flush','leaf',.1),PhenologyEvent('drop','fine_root',.2)))
        return carbon_day_stage(state,buffer,targets(),PARAMS,.25,1.,1,False,
            phenology=phenology,grazing=GRAZING)
    out=jax.jit(run)(.25)
    assert out.valid and out.phenology.valid and out.herbivory.valid
    jax.tree.map(lambda total,a,b:np.testing.assert_allclose(total,a+b),
        out.total_litter,out.turnover.litter,out.phenology.litter)
    expected=allocate_phase_one(out.aging.pools,jnp.sum(out.total_litter.leaf),
        out.total_litter.fine_root,1.,targets().storage,out.budget.net)
    jax.tree.map(np.testing.assert_allclose,out.allocation,expected)
    np.testing.assert_allclose(out.herbivory.by_age,out.phenology.pools.leaf*out.herbivory.fraction,atol=1e-14)
    residual=(carbon_total(out.state.carbon)-carbon_total(state.carbon)+carbon_total(out.total_litter)
        +out.herbivory.litter+out.herbivory.atmosphere+out.pending_carbon-out.budget.net)
    np.testing.assert_allclose(residual,0.,atol=1e-12)
    f=lambda drop:carbon_total(run(drop).state.carbon)+run(drop).pending_carbon
    eps=1e-5
    np.testing.assert_allclose(jax.grad(f)(.25),(f(.25+eps)-f(.25-eps))/(2*eps),rtol=1e-8,atol=1e-9)
