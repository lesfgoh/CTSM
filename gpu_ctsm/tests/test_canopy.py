"""Native enclosing canopy control, journals and complete host-memory rollback."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.demography.canopy import organize_canopy
from gpu_ctsm.demography.fusion import FusionExtra
from gpu_ctsm.demography.fusion_geometry import FusionGeometry
from gpu_ctsm.biogeochem.allometry import AllometricValue
from gpu_ctsm.biogeochem.litter import cold_fragmenting_litter,litter_total
from test_canopy_transfer import inputs,REFERENCE
from test_cohort_lifecycle import mapping


def area(s):
    return AllometricValue(jnp.where(s.active,s.plants.diameter,0.),jnp.ones_like(s.number),
        jnp.where(s.active,s.plants.diameter>0.,True))


def geometry(a,b,p):
    total=a.number*a.plants.diameter+b.number*b.plants.diameter
    return FusionGeometry(total/p.number,(a.number*a.height+b.number*b.height)/p.number,
        p.number,total,total,jnp.array(False),jnp.array(True))


def extra_fuse(a,b,p,g):
    # Explicit held host-field mean. Core native canopy history has its own
    # automatic source rule, independent of these test-only marker fields.
    return FusionExtra(jax.tree.map(lambda x,y:(a.number*x+b.number*y)/p.number,
        a.memory.extra,b.memory.extra),jnp.array(True))


def extra_area(s,a):return FusionExtra(s.memory.extra,jnp.array(True))
def extra_transfer(s,source,copy,a,updated):return FusionExtra(s.memory.extra,jnp.array(True))


def initial():
    s,_=inputs(REFERENCE['cases'][0])
    return s._replace(pft=jnp.where(s.active,jnp.arange(s.active.size),-1).astype(jnp.int32))


def run(s,patch_area=5.,exponent=2.,litter=None,max_layers=5,**kwargs):
    if litter is None:litter=cold_fragmenting_litter(3)
    return organize_canopy(s,litter,patch_area,area,geometry,mapping,competition_exponent=exponent,
        size_tolerance=.01,age_tolerance=.4,max_cohorts=16,nclmax=2,pft_capacity=3,
        max_fusion_passes=1,max_layers=max_layers,extra_area_update=extra_area,
        extra_transfer=extra_transfer,extra_fusion=extra_fuse,**kwargs)


def test_complete_canopy_balance_splits_into_upper_and_lower_layers():
    s=initial();out=jax.jit(run)(s)
    assert out.valid and out.iterations==1 and out.layers==2
    assert out.transfers==3 and out.fusions==0
    top=jnp.sum(jnp.where(out.inventory.active&(out.inventory.canopy_layer==1),out.memory.crown_area,0.))
    bottom=jnp.sum(jnp.where(out.inventory.active&(out.inventory.canopy_layer==2),out.memory.crown_area,0.))
    np.testing.assert_allclose([top,bottom],[5.,2.],rtol=1e-13,atol=1e-14)
    assert jnp.all(out.memory.yesterday_layer[out.inventory.active]==1.)
    assert litter_total(out.litter)==0. and abs(out.carbon_residual)<1e-12


import json
from pathlib import Path
import pytest
from gpu_ctsm.biogeochem.turnover import carbon_total
NATIVE=json.loads((Path(__file__).parents[1]/'fixtures/canopy_reference.json').read_text())


def native_inputs(case):
    s,_=inputs(dict(height=case['height'],individual_area=case['individual_area'],
        number=case['number'],layers=case['layers']),capacity=12)
    x=jnp.pad(jnp.asarray(case['mass_scale']),(0,9))
    old=jnp.arange(12)<3
    pools=s.plants.carbon._replace(leaf=jnp.stack((.04*x,.06*x),axis=-1),
        storage=.2*x,fine_root=.3*x,sapwood=.4*x,structural=.5*x,reproduction=.7*x)
    return s._replace(plants=s.plants._replace(carbon=pools),
        pft=jnp.where(old,jnp.arange(12),-1).astype(jnp.int32),
        isnew=jnp.pad(jnp.asarray(case['isnew'],bool),(0,9)))


compiled_native=jax.jit(lambda s,a,e:run(s,a,e))


@pytest.mark.parametrize('case',NATIVE['cases'],ids=lambda c:c['name'])
def test_complete_original_canopy_loop_matches_compiled_source(case):
    s=native_inputs(case)
    if not case['valid']:
        out=jax.jit(lambda s:run(s,case['patch_area'],case['exponent'],max_layers=15))(s)
        assert not out.valid and out.exhausted and not out.layer_overflow
        assert out.iterations==case['failure_counter']==10
        jax.tree.map(np.testing.assert_array_equal,out.inventory,s)
        assert litter_total(out.litter)==0.
        return
    out=compiled_native(s,jnp.array(case['patch_area']),jnp.array(case['exponent']))
    assert out.valid and out.fusions==0
    expected=case['summary']
    actual=[out.iterations,out.layers,out.zstar,out.demotion_rate[0],out.promotion_rate[0],
        out.demotion_carbon,out.promotion_carbon,*out.terminated_number,litter_total(out.litter)]
    np.testing.assert_allclose(actual,expected[:11],rtol=3e-12,atol=2e-13)
    m=out.inventory.active
    marker=out.inventory.memory.extra['memory']
    rows=jnp.stack((marker[:,0]-1.,out.inventory.number,out.inventory.canopy_layer,
        out.memory.crown_area,out.memory.yesterday_layer,*marker.T,carbon_total(out.inventory.plants.carbon)),axis=-1)[m]
    np.testing.assert_allclose(rows,jnp.asarray(case['expected']).reshape(-1,9),rtol=3e-12,atol=2e-13)
    assert abs(out.carbon_residual)<1e-10


def test_native_yesterday_layer_is_weighted_across_actual_cohort_fusion():
    s=initial()._replace(pft=jnp.where(initial().active,0,-1).astype(jnp.int32),
        canopy_layer=initial().canopy_layer.at[:3].set(jnp.array([1,2,2],jnp.int32)))
    out=organize_canopy(s,cold_fragmenting_litter(3),5.,area,geometry,mapping,competition_exponent=2.,
        size_tolerance=2.,age_tolerance=.4,max_cohorts=16,nclmax=2,pft_capacity=3,
        max_fusion_passes=1,max_layers=5,extra_area_update=extra_area,
        extra_transfer=extra_transfer,extra_fusion=extra_fuse)
    assert out.valid and out.fusions==2
    np.testing.assert_allclose(out.inventory.number[out.inventory.active],[4.,2.],rtol=1e-14)
    np.testing.assert_allclose(out.memory.yesterday_layer[out.inventory.active],[1.75,2.],rtol=1e-14)
    np.testing.assert_allclose(out.memory.crown_area[out.inventory.active],[5.,2.],rtol=1e-14)


def test_resource_failure_restores_physical_state_and_previous_canopy_memory():
    from gpu_ctsm.demography.canopy import CanopyMemory
    s=initial();stock=jax.tree.map(lambda x:x+1.,cold_fragmenting_litter(3))
    memory=CanopyMemory(jnp.where(s.active,123.,0.),jnp.where(s.active,2.,0.))
    capacity=run(s,2.,litter=stock,initial_memory=memory)
    assert not capacity.valid and capacity.cohort_overflow
    layer=run(s,litter=stock,max_layers=1,initial_memory=memory)
    assert not layer.valid and layer.layer_overflow
    case=next(c for c in NATIVE['cases'] if c['name']=='empty middle layer')
    sparse=native_inputs(case)
    old_memory=CanopyMemory(jnp.where(sparse.active,123.,0.),jnp.where(sparse.active,2.,0.))
    bound=run(sparse,case['patch_area'],case['exponent'],stock,max_balance_passes=1,initial_memory=old_memory)
    assert not bound.valid and bound.exhausted
    for out,old,previous in ((capacity,s,memory),(layer,s,memory),(bound,sparse,old_memory)):
        jax.tree.map(np.testing.assert_array_equal,out.inventory,old)
        jax.tree.map(np.testing.assert_array_equal,out.litter,stock)
        jax.tree.map(np.testing.assert_array_equal,out.memory,previous)


def test_late_host_validation_failure_restores_prior_termination_litter_and_memories():
    case=next(c for c in NATIVE['cases'] if c['name']=='remove depleted before balancing')
    s=native_inputs(case);stock=cold_fragmenting_litter(3)
    def bad(s,a):return FusionExtra(s.memory.extra,jnp.array(False))
    out=organize_canopy(s,stock,5.,area,geometry,mapping,competition_exponent=2.,
        size_tolerance=.01,age_tolerance=.4,max_cohorts=16,nclmax=2,pft_capacity=3,
        max_fusion_passes=1,max_layers=5,extra_area_update=bad,
        extra_transfer=extra_transfer,extra_fusion=extra_fuse)
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,s)
    jax.tree.map(np.testing.assert_array_equal,out.litter,stock)


def test_real_native_crown_allometry_and_fusion_balance_together():
    from test_fusion_geometry import HP,LP,CP,WP
    from gpu_ctsm.biogeochem.allometry import height_allometry
    from gpu_ctsm.biogeophys.vegetation_geometry import crown_area
    from gpu_ctsm.demography.fusion_geometry import fuse_geometry
    s=initial();d=jnp.zeros_like(s.number).at[:3].set(jnp.array([5.,4.8,4.5]))
    s=s._replace(plants=s.plants._replace(diameter=d),pft=jnp.where(s.active,0,-1).astype(jnp.int32),
        height=height_allometry(d,HP,mode=3,active=s.active).value,
        canopy_layer=s.canopy_layer.at[:3].set(jnp.array([1,2,2],jnp.int32)))
    def actual_area(s):
        h=height_allometry(s.plants.diameter,HP,mode=3,active=s.active)
        return crown_area(s.plants.diameter,h,LP,CP,.3,0.,leaf_mode=2,active=s.active)
    def actual_fusion(a,b,p):
        return fuse_geometry(a.plants.diameter,a.number,b.plants.diameter,b.number,HP,LP,CP,WP,
            .3,0.,p.plants.carbon.structural,p.canopy_trim,a.plants.phenology.leaf_elongation,
            a.plants.phenology.stem_elongation,woody=True,height_mode=3,leaf_mode=2,wood_mode=2)
    out=jax.jit(lambda s:organize_canopy(s,cold_fragmenting_litter(3),20.,actual_area,actual_fusion,mapping,
        competition_exponent=2.,size_tolerance=.3,age_tolerance=.4,max_cohorts=16,nclmax=2,pft_capacity=3,
        max_fusion_passes=1,max_layers=5,extra_area_update=extra_area,
        extra_transfer=extra_transfer,extra_fusion=extra_fuse))(s)
    assert out.valid and out.fusions>0
    np.testing.assert_allclose(jnp.sum(out.memory.crown_area),jnp.sum(actual_area(s).value*s.number),rtol=1e-12)
    top=jnp.sum(jnp.where(out.inventory.active&(out.inventory.canopy_layer==1),out.memory.crown_area,0.))
    np.testing.assert_allclose(top,20.,rtol=1e-12)


def test_combined_canopy_reverse_gradient_preserves_carbon_inventory():
    s=initial()
    def value(storage):
        out=run(s._replace(plants=s.plants._replace(carbon=s.plants.carbon._replace(storage=storage))),
            max_balance_passes=2)
        return jnp.sum(carbon_total(out.inventory.plants.carbon)*out.inventory.number)+5.*litter_total(out.litter)
    derivative=jax.jit(jax.grad(value))(s.plants.carbon.storage)
    np.testing.assert_allclose(derivative,s.number,rtol=1e-12,atol=1e-12)


def test_size_class_diagnostics_and_fusion_resource_failure():
    case=NATIVE['cases'][0];s=native_inputs(case)
    out=run(s,size_class=lambda s:jnp.maximum(s.pft,0),size_classes=3)
    assert out.valid
    expected=np.zeros(3)
    for row in case['expected']:
        if row[2]==2:expected[int(row[0])]+=row[1]
    np.testing.assert_allclose(out.demotion_rate,expected,rtol=1e-13)
    bad=run(s,size_class=lambda s:jnp.full(s.active.size,99,jnp.int32),size_classes=3)
    assert not bad.valid
    jax.tree.map(np.testing.assert_array_equal,bad.inventory,s)
    exhausted=organize_canopy(s,cold_fragmenting_litter(3),5.,area,geometry,mapping,
        competition_exponent=2.,size_tolerance=.01,age_tolerance=.4,max_cohorts=1,nclmax=2,pft_capacity=3,
        max_fusion_passes=1,max_layers=5,extra_area_update=extra_area,
        extra_transfer=extra_transfer,extra_fusion=extra_fuse)
    assert not exhausted.valid and exhausted.fusion_exhausted
    jax.tree.map(np.testing.assert_array_equal,exhausted.inventory,s)
