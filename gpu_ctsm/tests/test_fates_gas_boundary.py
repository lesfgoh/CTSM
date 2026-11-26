import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.fates_gas_boundary import (FatesRespirationHold,cold_respiration_hold,
    prepare_respiration_hold,fates_root_respiration)
from gpu_ctsm.biogeochem.carbon_balance import daily_carbon_budget
from gpu_ctsm.state.carbon import DailyCarbonState

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/fates_root_respiration_reference.json').read_text())
ROOTS=jnp.array([[.5,.3,.2],[.1,.2,.7]])


def hold():
    return FatesRespirationHold(jnp.array([10.,10.]),jnp.array([3.65,7.3]),jnp.array([1.825,.365]),
        jnp.array([4.525,2.335]),jnp.ones(2,bool))


def export(h,area=100.,isnew=None):
    return fates_root_respiration(h,jnp.array([10.,20.]),area,jnp.array([.7,.2]),ROOTS,
        jnp.zeros(2,bool) if isnew is None else isnew)


@pytest.mark.parametrize('case',range(4))
def test_compiled_original_export_and_new_cohort_exclusion(case):
    new=jnp.array([False,case==1]) if case!=2 else jnp.ones(2,bool)
    out=jax.jit(export)(hold(),200. if case==3 else 100.,new)
    assert out.valid
    np.testing.assert_allclose(out.value,REFERENCE['cases'][case],rtol=2e-14,atol=1e-22)
    np.testing.assert_allclose(jnp.sum(out.value),jnp.sum(out.cohort),rtol=1e-14)


def test_daily_budget_publishes_holds_before_buffer_reset_atomically():
    old=cold_respiration_hold(2)
    buffers=DailyCarbonState(jnp.array([.01,.02]),jnp.array([.005,.015]),jnp.zeros(2),jnp.full(2,86400.))
    budget=daily_carbon_budget(buffers,.25,jnp.ones(2))
    out=jax.jit(prepare_respiration_hold)(old,budget,365.)
    assert out.valid and jnp.all(out.state.initialized)
    np.testing.assert_allclose(out.state.maintenance,buffers.maintenance*365.)
    np.testing.assert_allclose(out.state.growth,.25*(buffers.gross-buffers.maintenance)*365.)
    assert export(out.state).valid
    bad=budget._replace(valid=jnp.array([True,False]))
    failed=prepare_respiration_hold(out.state,bad,365.)
    assert not failed.valid
    jax.tree.map(np.testing.assert_array_equal,failed.state,out.state)


def test_cold_new_cohorts_skip_unknown_payload_but_mature_cohorts_require_hold():
    old=cold_respiration_hold(2)
    assert export(old,isnew=jnp.ones(2,bool)).valid
    assert not export(old).valid
    payload=old._replace(maintenance=jnp.full(2,jnp.nan),growth=jnp.full(2,jnp.nan))
    out=export(payload,isnew=jnp.ones(2,bool))
    assert out.valid
    np.testing.assert_array_equal(out.value,jnp.zeros(3))


def test_daily_maintenance_gradient_reaches_methane_root_boundary():
    def response(maintenance):
        buffers=DailyCarbonState(jnp.array([.01,.02]),jnp.array([maintenance,.015]),jnp.zeros(2),jnp.full(2,86400.))
        budget=daily_carbon_budget(buffers,.25,jnp.ones(2))
        h=prepare_respiration_hold(cold_respiration_hold(2),budget,365.).state
        return jnp.sum(export(h).value*jnp.array([1.,2.,3.]))
    epsilon=1e-6
    np.testing.assert_allclose(jax.jit(jax.grad(response))(.005),
        (response(.005+epsilon)-response(.005-epsilon))/(2*epsilon),rtol=1e-8,atol=1e-12)


def test_source_root_export_replaces_template_and_invalid_receipt_rolls_back_record():
    from test_biogeochemical_record import setup
    from gpu_ctsm.driver.biogeochemical_record import accept_biogeochemical_record
    old,record,inputs=setup()
    root=export(hold())
    def accept(boundary):
        return accept_biogeochemical_record(old,record,inputs._replace(root_respiration_boundary=boundary),supplemental_nitrogen=True)
    actual=jax.jit(accept)(root)
    zero=accept(root._replace(value=jnp.zeros(3)))
    assert actual.committed and zero.committed
    prod=lambda result:result.biogeochemistry.gas.gas.gas.column.unsaturated.production
    np.testing.assert_allclose(prod(actual).oxygen_demand-prod(zero).oxygen_demand,
        root.value/12.011/inputs.gas_forcing.soil.thickness,rtol=1e-8,atol=1e-18)
    failed=accept(root._replace(valid=False))
    assert not failed.committed and failed.checkpoint.day.failed
    jax.tree.map(np.testing.assert_array_equal,failed.checkpoint.biogeochemistry,old.biogeochemistry)
    for field in ['land','clock','carbon','ledger']:
        jax.tree.map(np.testing.assert_array_equal,getattr(failed.checkpoint.day,field),getattr(old.day,field))
