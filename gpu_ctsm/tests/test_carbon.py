import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.respiration import storage_respiration_reduction,plant_maintenance_respiration,MaintenanceParameters
from gpu_ctsm.biogeochem.carbon_balance import accumulate_carbon,accumulate_carbon_totals,daily_carbon_budget
from gpu_ctsm.biogeochem.allocation import allocate_storage
from gpu_ctsm.state.carbon import DailyCarbonState,CohortCarbonRates,CohortCarbonTotals
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/carbon_reference.json').read_text())
PARAMS=MaintenanceParameters(1e-6,2.,.7,.3,.01,.02,.2,True)


@pytest.mark.parametrize('i',range(7))
def test_extracted_source_storage_throttling(i):
    fraction=[0.,.2,.5,1.2,.9,1.,.5][i];curve=[0.,.5,1.,1.,.3,.5,2.][i]
    out=jax.jit(storage_respiration_reduction)(.1 if i==5 else fraction*10.,0. if i==5 else 10.,curve,.8)
    assert out.valid
    np.testing.assert_allclose([out.factor,out.fraction],REFERENCE['reduction'][i],rtol=1e-13)


@pytest.mark.parametrize('i',range(4))
def test_extracted_source_whole_plant_maintenance_and_fixation(i):
    p=PARAMS._replace(fixation_respiration_fraction=0. if i==1 else .2,woody=i!=3)
    out=jax.jit(plant_maintenance_respiration)(3.,.2,2e-8,293.15+5*i,
        jnp.array([283.15,293.15,303.15]),jnp.array([.2,.3,.5]),.6,p,
        crown_reduction=.4 if i==2 else 0.)
    assert out.valid
    np.testing.assert_allclose([out.stem,out.coarse_root,out.fine_root,out.nitrogen_fixation,out.total],
        REFERENCE['maintenance'][i],rtol=1e-13)


@pytest.mark.parametrize('i',range(4))
def test_source_daily_growth_tax_keeps_negative_npp(i):
    g=[1.,.8,.5,0.][i];r=[.2,1.,.5,0.][i]
    out=daily_carbon_budget(DailyCarbonState(g,r,0.,86400.),.25,.1)
    assert out.valid and out.residual==0.
    np.testing.assert_allclose([out.growth,out.net],REFERENCE['daily_budget'][i],atol=1e-15)
    assert bool(out.allocation_ready)==(i!=1)


@pytest.mark.parametrize('i',range(5))
def test_source_storage_priority_and_deficit_precondition(i):
    out=jax.jit(allocate_storage)([0.,5.,10.,2.,.1][i],10.,[1.,1.,1.,-1.,-1.][i])
    np.testing.assert_allclose([out.storage,out.remaining,out.transfer],REFERENCE['storage'][i],atol=1e-14)
    assert bool(out.valid)==(i!=4)
    assert abs(out.residual)<1e-12


def test_daily_buffer_accumulates_once_and_rejects_boundary_crossing():
    rates=CohortCarbonRates(jnp.array([2e-6,3e-6]),jnp.array([1e-6,4e-6]),jnp.array([1e-9,0.]))
    initial=DailyCarbonState(*(jnp.zeros(2) for _ in range(4)))
    def step(s,_):
        out=accumulate_carbon(s,rates,900.)
        return out.state,out.valid
    final,valid=jax.jit(lambda s:jax.lax.scan(step,s,None,length=96))(initial)
    assert jnp.all(valid)
    np.testing.assert_allclose(final.gross,86400.*rates.gross,rtol=1e-13)
    np.testing.assert_allclose(final.maintenance,86400.*rates.maintenance,rtol=1e-13)
    assert not jnp.any(accumulate_carbon(final,rates,900.).valid)
    budget=daily_carbon_budget(final,.25,jnp.array([1.,1.]))
    assert jnp.all(budget.valid) and budget.net[1]<0.
    integrated=CohortCarbonTotals(*(3600.*x for x in rates))
    direct=accumulate_carbon_totals(initial,integrated,3600.)
    np.testing.assert_allclose(direct.state.gross,3600.*rates.gross)
    np.testing.assert_allclose(direct.state.elapsed,3600.)


def test_extracted_source_flux_accumulation_over_unequal_steps():
    state=DailyCarbonState(0.,0.,0.,0.)
    for dt in [900.,1800.,900.]:
        out=accumulate_carbon(state,CohortCarbonRates(1e-6,2e-7,3e-9),dt)
        assert out.valid
        state=out.state
    np.testing.assert_allclose(state[:3],REFERENCE['accumulation'],rtol=1e-13)
    assert state.elapsed==3600.


def test_inactive_cohorts_are_sanitized_before_respiration_and_accumulation():
    mask=jnp.array([True,False]);value=jnp.array([.5,jnp.nan])
    reduction=storage_respiration_reduction(value,1.,.5,.8,active=mask)
    assert jnp.all(reduction.valid) and reduction.factor[1]==0.
    out=plant_maintenance_respiration(value,value,value*1e-8,jnp.array([298.,jnp.nan]),
        jnp.array([[280.,290.],[jnp.nan,jnp.nan]]),jnp.array([[.4,.6],[jnp.nan,jnp.nan]]),
        reduction.factor,PARAMS,active=mask)
    assert jnp.all(out.valid) and out.total[1]==0.
    old=DailyCarbonState(*(jnp.array([0.,jnp.nan]) for _ in range(4)))
    state=accumulate_carbon(old,CohortCarbonRates(value,value,value),86400.,active=mask)
    assert jnp.all(state.valid)
    budget=daily_carbon_budget(state.state,.25,1.,active=mask)
    assert jnp.all(budget.valid) and budget.net[1]==0.
    grad=jax.grad(lambda v:storage_respiration_reduction(v,1.,.5,.8,active=mask).factor.sum())(value)
    assert jnp.all(jnp.isfinite(grad)) and grad[1]==0.


def test_respiration_and_storage_gradients_and_invalid_roots():
    response=lambda t:plant_maintenance_respiration(3.,.2,2e-8,t,
        jnp.array([283.15,293.15,303.15]),jnp.array([.2,.3,.5]),.6,PARAMS).total
    np.testing.assert_allclose(jax.grad(response)(298.),(response(298.001)-response(297.999))/.002,rtol=1e-7)
    f=lambda s:allocate_storage(s,10.,1.).storage
    np.testing.assert_allclose(jax.grad(f)(5.),(f(5.001)-f(4.999))/.002,rtol=1e-7)
    bad=plant_maintenance_respiration(3.,.2,2e-8,298.,jnp.array([280.,290.]),jnp.array([.3,.3]),.6,PARAMS)
    assert not bad.valid
    assert not storage_respiration_reduction(-.1,1.,.5,.8).valid
    assert jnp.isfinite(jax.grad(lambda c:storage_respiration_reduction(.5,1.,c,.8).factor)(1.))
