"""Original PromoteOrDemote values, copy ancestry, budgets and conditional AD."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.canopy_transfer import transfer_cohorts,canopy_transfer_areas
from gpu_ctsm.demography.cohorts import empty_cohort_inventory
from gpu_ctsm.demography.fusion import FusionExtra
from gpu_ctsm.state.carbon import CohortPlantState,CohortCarbonPools,DailyCarbonState
from gpu_ctsm.state.phenology import CohortPhenologyState

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/canopy_transfer_reference.json').read_text())


def inputs(case,capacity=8):
    n=len(case['height']);mask=jnp.arange(capacity)<n
    pad=lambda x,dtype=jnp.float64:jnp.pad(jnp.asarray(x,dtype),(0,capacity-n))
    x=pad(list(range(1,n+1)))
    memories=jnp.stack((x,jnp.where(mask,x+1.,0.),jnp.where(mask,x+2.,0.)),axis=-1)
    s=empty_cohort_inventory(capacity,2,2,extra={'memory':memories})
    pools=CohortCarbonPools(jnp.stack((.04*x,.06*x),axis=-1),.3*x,.4*x,.5*x,.2*x,.7*x)
    ph=CohortPhenologyState(jnp.where(mask,2,0).astype(jnp.int32),mask*1.,mask*.9,mask*.8)
    hold=s.memory.respiration._replace(gross=x,maintenance=.1*x,net=.9*x,initialized=mask)
    memory=s.memory._replace(respiration=hold,carbon=DailyCarbonState(.1*x,.01*x,jnp.zeros(capacity),mask*1000.),
        conductance=x*2.,year_net_uptake=jnp.stack((-x,jnp.where(mask,999.,0.)),axis=-1),
        net_allocation=jax.tree.map(lambda v:-.1*v,pools))
    s=s._replace(plants=CohortPlantState(pad(case['individual_area']),pools,ph),number=pad(case['number']),
        height=pad(case['height']),pft=jnp.where(mask,0,-1).astype(jnp.int32),
        canopy_layer=pad(case['layers'],jnp.int32),canopy_trim=.8*mask,crown_damage=mask.astype(jnp.int32),
        leaf_to_root_ratio=mask*1.,active=mask,memory=memory)
    return s,pad(case['individual_area'])


def update(s,source,is_copy,area,updated):return FusionExtra(s.memory.extra,jnp.array(True))


def run(case,s=None,per=None):
    initial,areas=inputs(case)
    return transfer_cohorts(initial if s is None else s,areas if per is None else per,case['target_layer'],
        case['target'],case['exponent'],phase=case['phase'],pft_capacity=1,extra_update=update)


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_complete_native_promote_or_demote_and_diagnostics(case):
    s,per=inputs(case)
    out=jax.jit(lambda s,p:run(case,s,p))(s,per)
    assert out.valid
    m=out.inventory.active;n=int(jnp.sum(m))
    fields=[out.source_index,out.is_copy.astype(jnp.int32),out.inventory.number,
        out.inventory.canopy_layer,out.crown_area,*out.inventory.memory.extra['memory'].T]
    np.testing.assert_allclose(jnp.stack(fields,axis=-1)[:n],case['expected'],rtol=2e-13,atol=2e-14)
    moved=jnp.sum(out.moved_number)
    diagnostic=[moved if case['phase']==1 else 0.,moved if case['phase']==2 else 0.,
        out.moved_carbon if case['phase']==1 else 0.,out.moved_carbon if case['phase']==2 else 0.]
    np.testing.assert_allclose(diagnostic,case['diagnostics'],rtol=2e-13,atol=2e-14)
    assert abs(out.carbon_residual)<1e-12 and abs(out.number_residual)<1e-12
    for actual,original in [(out.inventory.plants.carbon,s.plants.carbon),
        (out.inventory.plants.phenology,s.plants.phenology),(out.inventory.memory,s.memory)]:
        jax.tree.map(lambda a,b:np.testing.assert_array_equal(a[m],b[out.source_index[m]]),actual,original)


def test_split_capacity_overflow_and_invalid_host_state_restore_all_fields():
    case=REFERENCE['cases'][0];s,per=inputs(case,capacity=3)
    out=run(case,s,per)
    assert out.overflow and not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,s)
    s,per=inputs(case)
    def bad(s,source,copy,area,updated):return FusionExtra(s.memory.extra,jnp.array(False))
    out=transfer_cohorts(s,per,1,case['target'],case['exponent'],phase=1,pft_capacity=1,extra_update=bad)
    assert not out.valid and not out.overflow
    jax.tree.map(np.testing.assert_array_equal,out.inventory,s)


def test_promotion_to_layer_zero_is_rejected_atomically():
    case=REFERENCE['cases'][0];s,per=inputs(case)
    out=transfer_cohorts(s,per,1,20.,2.,phase=2,pft_capacity=1,extra_update=update)
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,s)


@pytest.mark.parametrize('phase',[1,2])
@pytest.mark.parametrize('exponent',[-1.,0.,2.])
def test_area_transfer_ad_matches_finite_differences_away_from_events(phase,exponent):
    area=jnp.array([2.,2.,3.]);height=jnp.array([12.,8.,4.]);active=jnp.ones(3,bool)
    def value(target):
        output=canopy_transfer_areas(area,height,active,target,exponent,phase=phase)
        return jnp.vdot(output.area,jnp.array([1.,2.,4.]))
    point=jnp.array(1.);step=1e-5
    derivative=jax.jit(jax.grad(value))(point)
    expected=(value(point+step)-value(point-step))/(2.*step)
    np.testing.assert_allclose(derivative,expected,rtol=2e-9)
    tangent=jax.jvp(value,(point,),(jnp.ones_like(point),))[1]
    np.testing.assert_allclose(tangent,derivative,rtol=1e-14)


def test_split_retains_total_carbon_parameter_gradient_and_inactive_nan_masking():
    case=REFERENCE['cases'][0];s,per=inputs(case)
    def value(storage):
        out=run(case,s._replace(plants=s.plants._replace(carbon=s.plants.carbon._replace(storage=storage))),per)
        return jnp.sum(jnp.where(out.inventory.active,out.inventory.number*out.inventory.plants.carbon.storage,0.))
    derivative=jax.jit(jax.grad(value))(s.plants.carbon.storage)
    np.testing.assert_allclose(derivative,s.number,rtol=1e-14,atol=1e-14)
    s=s._replace(height=jnp.where(s.active,s.height,jnp.nan))
    out=jax.jit(lambda s,p:run(case,s,p))(s,jnp.where(s.active,per,jnp.nan))
    assert out.valid


def test_zero_and_trivial_area_transfers_bypass_unused_overflowing_weights():
    area=jnp.array([2.,2.,3.]);height=jnp.array([12.,8.,4.]);m=jnp.ones(3,bool)
    for target in (0.,20.):
        def value(exponent):
            out=canopy_transfer_areas(area,height,m,target,exponent,phase=2)
            return jnp.sum(out.area)
        out=canopy_transfer_areas(area,height,m,target,1e4,phase=2)
        assert out.valid and out.valid.dtype==jnp.bool_
        np.testing.assert_array_equal(out.area,area if target else jnp.zeros_like(area))
        assert jax.jit(jax.grad(value))(1e4)==0.


def test_partial_transfer_can_leave_zero_count_original_until_level_one():
    case=next(c for c in REFERENCE['cases'] if c['name']=='rounded zero moved counts')
    out=run(case)
    assert out.valid and jnp.sum(out.inventory.active)==6
    assert jnp.sum(out.inventory.active&(out.inventory.number==0.))==3
    from gpu_ctsm.demography.termination import terminate_cohorts
    from gpu_ctsm.biogeochem.litter import cold_fragmenting_litter,litter_total
    from test_cohort_lifecycle import mapping
    roots,tissue=mapping(out.inventory)
    terminated=terminate_cohorts(out.inventory,cold_fragmenting_litter(3),roots,tissue,1.,
        level=1,nclmax=2,pft_capacity=1)
    assert terminated.valid and jnp.sum(terminated.inventory.active)==3
    assert litter_total(terminated.litter)==0.


def test_extra_crown_area_refresh_uses_native_target_selection_and_copy_counts():
    case=REFERENCE['cases'][9];s,per=inputs(case)
    cached=jnp.where(s.active,123.,0.)
    s=s._replace(memory=s.memory._replace(extra={'area':cached}))
    def refresh(p,source,copy,area,updated):
        return FusionExtra({'area':jnp.where(updated,area,p.memory.extra['area'])},jnp.array(True))
    out=transfer_cohorts(s,per,case['target_layer'],case['target'],case['exponent'],
        phase=case['phase'],pft_capacity=1,extra_update=refresh)
    assert out.valid
    np.testing.assert_array_equal(out.inventory.memory.extra['area'][out.area_updated],out.crown_area[out.area_updated])
    assert jnp.all(out.inventory.memory.extra['area'][out.inventory.active&~out.area_updated]==123.)
