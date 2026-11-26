import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.state.carbon import CohortCarbonPools,CohortPlantState,DailyCarbonState
from gpu_ctsm.biogeochem.fates_npp_boundary import fates_patch_npp,net_allocation_from_carbon_stage
from gpu_ctsm.driver.carbon_day import carbon_day_stage
from gpu_ctsm.biogeochem.phenology_fluxes import PhenologyEvent,PhenologyInputs
from test_vegetation import POOLS,PARAMS,targets
from test_herbivory import INPUT as GRAZING

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/fates_npp_reference.json').read_text())


def export(case=0,scale=1.):
    i=jnp.arange(1.,4.)*scale
    net=CohortCarbonPools(((-.02 if case==3 else .001)*i)[:,None],.002*i,.003*i,.005*i,.004*i,.006*i)
    return fates_patch_npp(net,jnp.array([10.,20.,5.]),jnp.array([0,0,1]),jnp.array([100.,50.]),
        jnp.array([.7,.2,.5]),jnp.array([False,case==1,False]),bare=jnp.array([False,case==2]))


@pytest.mark.parametrize('case',range(4))
def test_original_compiled_patch_npp_partition_and_signed_allocation(case):
    out=jax.jit(lambda:export(case))()
    assert out.valid
    actual=jnp.concatenate((out.aboveground,out.belowground,out.annual_sum))
    np.testing.assert_allclose(actual,REFERENCE['cases'][case],rtol=2e-13,atol=1e-16)


def test_actual_daily_stage_net_allocation_excludes_litter_and_grazing():
    events=PhenologyInputs((PhenologyEvent('drop','leaf',.25),PhenologyEvent('flush','leaf',.1)))
    stage=carbon_day_stage(CohortPlantState(10.,POOLS),DailyCarbonState(.1,.02,0.,86400.),
        targets(),PARAMS,.25,1.,1,False,phenology=events,grazing=GRAZING)
    out=jax.jit(net_allocation_from_carbon_stage)(stage)
    assert stage.valid and out.valid
    assert abs(out.residual)<1e-10
    expected=stage.phenology.net_allocation.storage+stage.state.carbon.storage-stage.aging.pools.storage
    np.testing.assert_allclose(out.value.storage,expected,atol=1e-14)
    # Selected stage has real leaf losses; these cannot be counted as negative NPP allocation.
    assert not jnp.allclose(out.value.leaf,stage.state.carbon.leaf-POOLS.leaf)


def test_patch_allocation_gradient():
    f=lambda scale:jnp.sum(export(scale=scale).annual_sum)
    eps=1e-6
    np.testing.assert_allclose(jax.jit(jax.grad(f))(1.),(f(1.+eps)-f(1.-eps))/(2*eps),rtol=1e-8)


def test_patch_export_replaces_methane_inputs_and_invalid_npp_rolls_back_record():
    from test_biogeochemical_record import setup
    from gpu_ctsm.driver.biogeochemical_record import accept_biogeochemical_record
    old,record,inputs=setup()
    npp=export()
    def run(npp):
        return accept_biogeochemical_record(old,record,inputs._replace(patch_npp_boundary=npp),supplemental_nitrogen=True)
    accepted=jax.jit(run)(npp)
    assert accepted.committed
    # Replacing unrelated template NPP cannot override the explicit receipt.
    changed=inputs._replace(gas_forcing=inputs.gas_forcing._replace(patches=inputs.gas_forcing.patches._replace(
        annual_npp=jnp.full(2,1e6))),patch_npp_boundary=npp)
    same=jax.jit(lambda:accept_biogeochemical_record(old,record,changed,supplemental_nitrogen=True))()
    jax.tree.map(lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12),same.checkpoint.biogeochemistry,accepted.checkpoint.biogeochemistry)
    failed=run(npp._replace(valid=False))
    assert not failed.committed and failed.checkpoint.day.failed
    jax.tree.map(np.testing.assert_array_equal,failed.checkpoint.biogeochemistry,old.biogeochemistry)
    for field in ['land','clock','carbon','ledger']:
        jax.tree.map(np.testing.assert_array_equal,getattr(failed.checkpoint.day,field),getattr(old.day,field))
