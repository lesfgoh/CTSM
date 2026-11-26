import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.allometry import (HeightParameters,LeafParameters,height_allometry,
    maximum_leaf_allometry,allometric_targets)
from gpu_ctsm.biogeochem.turnover import TurnoverParameters,maintenance_turnover,age_leaves,carbon_total
from gpu_ctsm.biogeochem.allocation import allocate_phase_one
from gpu_ctsm.driver.carbon_day import carbon_day_stage
from gpu_ctsm.state.carbon import CohortCarbonPools,CohortPlantState,DailyCarbonState

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/vegetation_reference.json').read_text())
LEAF=LeafParameters(.1,.8,.2,.6,2.,.02,30.)
HEIGHT=[HeightParameters(.64,.37,0.,30.),HeightParameters(40.,-.05,.7,30.),
    HeightParameters(1.1,.6,0.,30.),HeightParameters(.8,.7,-.03,30.),HeightParameters(40.,.8,10.,30.)]
PARAMS=TurnoverParameters(10.,2.,jnp.array([.1,.5,2.]),jnp.array([.2,1.,4.]),.5)
POOLS=CohortCarbonPools(jnp.array([1.,2.,3.]),2.,5.,10.,1.,.4)


@pytest.mark.parametrize('mode',range(1,6))
@pytest.mark.parametrize('j,diameter',[(0,10.),(1,30.),(2,40.)])
def test_source_allometry_values_derivatives_and_cap_convention(mode,j,diameter):
    def evaluate(d):
        h=height_allometry(d,HEIGHT[mode-1],mode=mode)
        b=maximum_leaf_allometry(d,h,LEAF,mode=mode)
        return h,b
    h,b=jax.jit(evaluate)(diameter)
    assert h.valid and b.valid
    np.testing.assert_allclose([h.value,h.derivative,b.value,b.derivative],
        REFERENCE['allometry'][(mode-1)*3+j],rtol=1e-12,atol=1e-13)
    np.testing.assert_allclose(jax.grad(lambda d:evaluate(d)[0].value)(diameter),h.derivative,rtol=1e-12,atol=1e-13)
    np.testing.assert_allclose(jax.grad(lambda d:evaluate(d)[1].value)(diameter),b.derivative,rtol=1e-12,atol=1e-13)


def targets(d=10.,**options):
    return allometric_targets(d,HEIGHT[2],LEAF,.6,.25,.8,.4,1.2,.5,
        height_mode=3,leaf_mode=2,**options)


@pytest.mark.parametrize('root_mode',[1,2])
@pytest.mark.parametrize('storage_mode',[1,2])
def test_source_trim_damage_and_phenology_target_modes(root_mode,storage_mode):
    out=jax.jit(lambda d:targets(d,root_mode=root_mode,storage_mode=storage_mode))(10.)
    assert out.valid
    np.testing.assert_allclose([out.leaf,out.fine_root,out.storage],
        REFERENCE['targets'][(root_mode-1)*2+storage_mode-1],rtol=1e-13)
    # Fully flushed target is independent of current elongation.
    np.testing.assert_allclose(out.flushed_leaf,out.leaf/.8,rtol=1e-13)


@pytest.mark.parametrize('i',range(4))
def test_source_maintenance_turnover_and_snapshot_leaf_aging(i):
    layer=2 if i==1 else 1
    out=jax.jit(maintenance_turnover)(POOLS,PARAMS,layer,i!=3,i==2)
    assert out.valid
    losses=[out.litter.leaf.sum(),*out.litter[1:]]
    np.testing.assert_allclose(losses,REFERENCE['turnover'][i],rtol=1e-13)
    assert abs(out.residual)<1e-10
    aged=jax.jit(age_leaves)(POOLS,PARAMS,layer)
    assert aged.valid
    np.testing.assert_allclose(aged.pools.leaf,REFERENCE['aging'][i],rtol=1e-13)
    np.testing.assert_allclose(aged.net_allocation.sum(),0.,atol=1e-15)


@pytest.mark.parametrize('i',range(8))
def test_source_phase_one_repair_and_storage(i):
    p=CohortCarbonPools(jnp.array([.1,.2,.3]),.4,2.,3.,.05 if i in (1,6) else .2,.1)
    net=0. if i==1 else .3 if i==3 else -1. if i==4 else -.01 if i==7 else .1
    lt,rt=(0.,0.) if i==5 else (.1,.05)
    out=jax.jit(allocate_phase_one)(p,lt,rt,1.,0. if i==7 else 1.,net,deciduous=i in (2,3),hydraulic_dormant=i==3)
    np.testing.assert_allclose([out.pools.leaf[0],out.pools.leaf.sum(),out.pools.fine_root,
        out.pools.storage,out.remaining,out.repair.leaf_allocation+out.repair.root_allocation+out.repair.unmet],
        REFERENCE['phase_one'][i],atol=1e-14,rtol=1e-13)
    assert bool(out.valid)==(i!=4)
    if i in (1,6):assert out.pools.storage==0.
    assert abs(out.residual)<1e-10


def test_daily_stage_preserves_all_carbon_in_pools_litter_and_pending_budget():
    state=CohortPlantState(10.,POOLS)
    buffer=DailyCarbonState(.1,.02,0.,86400.)
    out=jax.jit(carbon_day_stage)(state,buffer,targets(),PARAMS,.25,1.,1,False)
    assert out.valid and out.needs_further_allocation
    assert out.state.diameter==state.diameter
    np.testing.assert_allclose(carbon_total(out.state.carbon)+carbon_total(out.turnover.litter)+out.pending_carbon,
        carbon_total(state.carbon)+out.budget.net,atol=1e-12)
    assert abs(out.carbon_residual)<1e-10
    negative=carbon_day_stage(state,DailyCarbonState(0.,.01,0.,86400.),targets(),PARAMS,.25,1.,1,False)
    assert negative.valid and negative.pending_carbon==0.
    assert negative.state.carbon.storage<state.carbon.storage
    unfunded=carbon_day_stage(state,DailyCarbonState(0.,10.,0.,86400.),targets(),PARAMS,.25,1.,1,False)
    assert not unfunded.valid and not unfunded.budget.allocation_ready


def test_aging_understory_gate_and_no_negative_pool_clipping():
    p=PARAMS._replace(leaf_lifetime=jnp.array([0.,.5,2.]))
    out=age_leaves(POOLS,p,2)
    assert out.valid and out.pools.leaf[0]==POOLS.leaf[0]
    assert out.pools.leaf[-1]>POOLS.leaf[-1]
    bad=PARAMS._replace(root_lifetime=.001)
    assert not maintenance_turnover(POOLS,bad,1,True,False).valid
    assert not age_leaves(POOLS,PARAMS._replace(understory_leaf_lifetime=jnp.zeros(3)),2).valid
    assert not maintenance_turnover(POOLS,PARAMS,1.5,True,False).valid


def test_masked_batches_and_conditional_carbon_gradients():
    mask=jnp.array([True,False])
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.full_like(jnp.asarray(x),jnp.nan))),POOLS)
    out=jax.jit(maintenance_turnover)(batch,PARAMS,1,True,False,active=mask)
    assert jnp.all(out.valid)
    np.testing.assert_array_equal(out.pools.leaf[1],0.)
    allom=allometric_targets(jnp.array([10.,jnp.nan]),HEIGHT[2],LEAF,.6,.25,.8,.4,1.2,.5,
        height_mode=3,leaf_mode=2,active=mask)
    assert jnp.all(allom.valid) and allom.leaf[1]==0.
    buffer=DailyCarbonState(jnp.array([.1,jnp.nan]),jnp.array([.02,jnp.nan]),jnp.array([0.,jnp.nan]),jnp.array([86400.,jnp.nan]))
    stage=jax.jit(carbon_day_stage)(CohortPlantState(jnp.array([10.,jnp.nan]),batch),buffer,allom,PARAMS,.25,1.,1,False,active=mask)
    assert jnp.all(stage.valid)
    response=lambda gross:carbon_day_stage(CohortPlantState(10.,POOLS),
        DailyCarbonState(gross,.02,0.,86400.),targets(),PARAMS,.25,1.,1,False).pending_carbon
    eps=1e-5
    np.testing.assert_allclose(jax.jit(jax.grad(response))(.1),(response(.1+eps)-response(.1-eps))/(2*eps),rtol=1e-7)
    # At a funding bound the selected branch must retain a conservative tangent.
    f=lambda b:carbon_total(allocate_phase_one(POOLS._replace(storage=.05),.1,.05,1.,1.,b).pools)+allocate_phase_one(POOLS._replace(storage=.05),.1,.05,1.,1.,b).remaining
    np.testing.assert_allclose(jax.grad(f)(.1),1.,atol=1e-14)
