"""Native donor insertion, absolute counts, patch stock/history journals."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.patch_fusion import PatchState,fuse_patch_pair
from gpu_ctsm.demography.canopy import CanopyMemory
from gpu_ctsm.demography.fusion import FusionExtra
from gpu_ctsm.biogeochem.running_summary import initialize_fixed_window,fuse_fixed_window
from test_cohort_insertion import initial_inventory
from test_patch_litter import inputs as litter_inputs

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/patch_pair_reference.json').read_text())


def inputs(index=0,capacity=6):
    patches=[]
    for side in (0,1):
        empty=index in ((2,4) if side==0 else (3,4))
        s=initial_inventory(capacity,empty=empty)
        if index==1:
            # Native fixture constructs all-height ties through InsertCohort,
            # giving [3,2,1], unlike overwriting the old [1,3,2] heights.
            order=jnp.arange(capacity).at[:3].set(jnp.array([1,2,0]))
            s=jax.tree.map(lambda x:x[order],s)
        identity=jnp.where(s.active,s.memory.extra['identity']+side*3,-1)
        memory=s.memory._replace(extra={**s.memory.extra,'identity':identity})
        height=s.height.at[0].set(12. if side else 10.)
        if index==1:height=jnp.where(s.active,5.,0.)
        height=jnp.where(s.active,height,0.)
        s=s._replace(height=height,memory=memory)
        summary=initialize_fixed_window(300.-10.*side,3600.,offset=10800.).state
        patches.append(PatchState(jnp.array(10+side,jnp.int32),jnp.array(True),jnp.array(2.+side),
            jnp.array(40.-30.*side),jnp.array(-1e36),jnp.array(1,jnp.int32),jnp.array(-999,jnp.int32),
            jnp.array(2-side,jnp.int32),jnp.array(3.-2.*side),s,
            CanopyMemory(jnp.where(s.active,identity*.1*s.number,0.),jnp.where(s.active,1.+side,0.)),
            litter_inputs('recipient' if side==0 else 'donor'),{'temperature':summary,'fuel':jnp.array(1.+2.*side)}))
    return tuple(patches)


def extra(recipient,donor,proposal,w):
    temperature=fuse_fixed_window(recipient.extra['temperature'],donor.extra['temperature'],w)
    return FusionExtra({'temperature':temperature.state,'fuel':
        (donor.extra['fuel']*donor.area+recipient.extra['fuel']*recipient.area)/proposal.area},temperature.valid)


def run(a,b):return fuse_patch_pair(a,b,pft_capacity=3,extra_fusion=extra)


@pytest.mark.parametrize('index',range(5))
def test_native_patch_scalar_means_and_complete_shortest_first_donor_insertion(index):
    recipient,donor=inputs(index)
    out=jax.jit(run)(recipient,donor)
    assert out.valid and not out.donor.active and out.donor.area==0.
    expected=REFERENCE['cases'][index]
    r=out.recipient
    np.testing.assert_allclose([r.area,r.age,r.anthropogenic_age,r.zstar],expected['summary'][1:],rtol=2e-15)
    m=r.cohorts.active
    rows=jnp.stack((r.cohorts.memory.extra['identity'],r.cohorts.number,r.cohorts.height,
        r.canopy.crown_area,r.canopy.yesterday_layer),axis=-1)[m]
    np.testing.assert_allclose(rows,jnp.asarray(expected['cohorts']).reshape(-1,5),rtol=2e-15,atol=1e-16)
    # Stored layer count is retained by fuse_2_patches, not preemptively rebuilt.
    assert r.layers==recipient.layers
    for i in np.flatnonzero(np.asarray(m)):
        source=recipient if out.source_patch[i]==0 else donor
        slot=int(out.source_cohort[i])
        jax.tree.map(lambda a,b:np.testing.assert_array_equal(a[i],b[slot]),r.cohorts.plants.carbon,source.cohorts.plants.carbon)
        jax.tree.map(lambda a,b:np.testing.assert_array_equal(a[i],b[slot]),r.cohorts.memory,source.cohorts.memory)
    assert abs(out.carbon_residual)<1e-10 and abs(out.number_residual)<1e-12 and out.area_residual==0.
    np.testing.assert_allclose(r.extra['temperature'].mean,294.,rtol=1e-15)
    np.testing.assert_allclose(r.extra['fuel'],2.2,rtol=1e-15)


def test_overflow_labels_same_identity_or_late_history_failure_restore_both_patches():
    small_a,small_b=inputs(capacity=5)
    out=run(small_a,small_b)
    assert out.overflow and not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.recipient,small_a)
    jax.tree.map(np.testing.assert_array_equal,out.donor,small_b)
    a,b=inputs()
    wrong_history=b._replace(extra={**b.extra,'temperature':b.extra['temperature']._replace(index=jnp.array(4,jnp.int32))})
    for donor in (b._replace(identifier=a.identifier),b._replace(landuse=jnp.array(2,jnp.int32)),wrong_history):
        out=run(a,donor)
        assert not out.valid
        jax.tree.map(np.testing.assert_array_equal,out.recipient,a)
        jax.tree.map(np.testing.assert_array_equal,out.donor,donor)
    out=fuse_patch_pair(a,b._replace(nocomp_label=jnp.array(1,jnp.int32)),pft_capacity=3,nocomp=True,extra_fusion=extra)
    assert not out.valid
    with pytest.raises(ValueError,match='patch host memories'):fuse_patch_pair(a,b,pft_capacity=3)


def test_absolute_cohort_mass_gradient_and_clock_zero_history_behavior():
    a,b=inputs()
    def value(storage):
        r=run(a._replace(cohorts=a.cohorts._replace(plants=a.cohorts.plants._replace(
            carbon=a.cohorts.plants.carbon._replace(storage=storage)))),b).recipient
        return jnp.sum(jnp.where(r.cohorts.active,r.cohorts.number*r.cohorts.plants.carbon.storage,0.))
    derivative=jax.jit(jax.grad(value))(a.cohorts.plants.carbon.storage)
    np.testing.assert_allclose(derivative,a.cohorts.number,rtol=1e-14,atol=1e-14)
    a=a._replace(extra={**a.extra,'temperature':a.extra['temperature']._replace(index=jnp.array(0,jnp.int32))})
    b=b._replace(extra={**b.extra,'temperature':b.extra['temperature']._replace(index=jnp.array(0,jnp.int32))})
    out=run(a,b)
    assert out.valid
    jax.tree.map(np.testing.assert_array_equal,out.recipient.extra['temperature'],a.extra['temperature'])


def test_patch_transfer_then_actual_cohort_fusion_preserves_absolute_plant_and_litter_mass():
    from gpu_ctsm.demography.fusion import fuse_cohorts
    from test_fusion import analytic_geometry
    from gpu_ctsm.biogeochem.turnover import active_pools,carbon_total
    from gpu_ctsm.biogeochem.litter import litter_total
    a,b=inputs()
    merged=run(a,b)
    assert merged.valid
    def fuse_mem(a,b,p,g):
        # Markers are test-only; identity follows native current recipient.
        return FusionExtra({'identity':a.memory.extra['identity'],
            'marker':(a.number*a.memory.extra['marker']+b.number*b.memory.extra['marker'])/p.number},jnp.array(True))
    old=merged.recipient.cohorts
    # Both patches' mature cohorts share the actual daily buffer clock before
    # fusion; their source holds and all absolute populations remain explicit.
    old=old._replace(memory=old.memory._replace(carbon=old.memory.carbon._replace(elapsed=old.active*1000.)))
    fused=fuse_cohorts(old,analytic_geometry,size_tolerance=.01,age_tolerance=.4,max_cohorts=6,
        pft_capacity=3,max_passes=1,extra_fusion=fuse_mem)
    assert fused.valid and fused.fusions==3
    total=lambda s:jnp.sum(carbon_total(active_pools(s.plants.carbon,s.active))*jnp.where(s.active,s.number,0.))
    np.testing.assert_allclose(total(fused.inventory),total(a.cohorts)+total(b.cohorts),rtol=1e-14)
    np.testing.assert_allclose(jnp.sum(jnp.where(fused.inventory.active,fused.inventory.number,0.)),12.)
    np.testing.assert_allclose(merged.recipient.area*litter_total(merged.recipient.litter.pools),
        a.area*litter_total(a.litter.pools)+b.area*litter_total(b.litter.pools),rtol=1e-14)


def test_post_patch_cohort_consumer_carries_canopy_history_and_rolls_back_on_bound_failure():
    from gpu_ctsm.demography.patch_fusion import fuse_patch_cohorts
    from test_fusion import analytic_geometry
    a,b=inputs();merged=run(a,b)
    assert merged.valid
    def memory(a,b,p,g):
        return FusionExtra({'identity':a.memory.extra['identity'],'marker':
            (a.number*a.memory.extra['marker']+b.number*b.memory.extra['marker'])/p.number},jnp.array(True))
    out=fuse_patch_cohorts(merged.recipient,analytic_geometry,pft_capacity=3,size_tolerance=.01,
        age_tolerance=.4,max_cohorts=6,max_passes=1,extra_fusion=memory)
    assert out.valid and out.fusions==3
    np.testing.assert_allclose(out.patch.canopy.yesterday_layer[out.patch.cohorts.active],1.5,rtol=1e-15)
    assert out.patch.layers==merged.recipient.layers
    failed=fuse_patch_cohorts(merged.recipient,analytic_geometry,pft_capacity=3,size_tolerance=.01,
        age_tolerance=.4,max_cohorts=1,max_passes=1,extra_fusion=memory)
    assert not failed.valid and failed.exhausted
    jax.tree.map(np.testing.assert_array_equal,failed.patch,merged.recipient)
