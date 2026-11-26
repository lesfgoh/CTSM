"""Compiled native traversal and independent whole-inventory conservation."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.cohorts import empty_cohort_inventory
from gpu_ctsm.demography.fusion import fuse_cohorts,fusion_eligible,FusionExtra
from gpu_ctsm.demography.fusion_geometry import FusionGeometry
from gpu_ctsm.state.carbon import CohortCarbonPools,CohortPlantState,DailyCarbonState
from gpu_ctsm.state.phenology import CohortPhenologyState

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/fusion_reference.json').read_text())


def inputs(case):
    n=len(case['diameter']);capacity=max(n+1,2)
    s=empty_cohort_inventory(capacity,2,2)
    def pad(value,dtype=jnp.float64):return jnp.pad(jnp.asarray(value,dtype),(0,capacity-n))
    mask=jnp.arange(capacity)<n
    x=pad(list(range(1,n+1)))
    pools=s.plants.carbon._replace(storage=x*.7)
    allocation=s.plants.carbon._replace(storage=-x*.2)
    ph=CohortPhenologyState(jnp.where(mask,2,0).astype(jnp.int32),mask*1.,mask*1.,mask*1.)
    hold=s.memory.respiration._replace(gross=x,maintenance=jnp.where(mask,x-.7,0.),
        growth=jnp.where(mask,x-.6,0.),net=jnp.where(mask,x-.5,0.),initialized=mask&~pad(case['isnew'],bool))
    uptake=jnp.pad(jnp.asarray(case['uptake'],jnp.float64).reshape(n,2),((0,capacity-n),(0,0)))
    memory=s.memory._replace(respiration=hold,carbon=DailyCarbonState(jnp.where(mask,x-.9,0.),
        jnp.where(mask,x-.8,0.),jnp.zeros(capacity),mask*1000.),conductance=jnp.where(mask,99.+x,0.),
        year_net_uptake=uptake,net_allocation=allocation)
    return s._replace(plants=CohortPlantState(pad(case['diameter']),pools,ph),number=x,age=pad(case['age']),
        height=pad(case['diameter']),pft=jnp.where(mask,pad(case['pft'],jnp.int32),-1),
        canopy_layer=pad(case['layer'],jnp.int32),canopy_trim=jnp.where(mask,.95-.05*x,0.),
        crown_damage=pad(case['damage'],jnp.int32),leaf_to_root_ratio=mask*1.,active=mask,
        isnew=pad(case['isnew'],bool),memory=memory)


def analytic_geometry(a,b,p):
    area=a.number*a.plants.diameter**2+b.number*b.plants.diameter**2
    d=jnp.sqrt(area/p.number)
    return FusionGeometry(d,d,p.number,area,area,jnp.array(False),jnp.array(True))


def run(case,s=None,**kwargs):
    return fuse_cohorts(inputs(case) if s is None else s,analytic_geometry,
        size_tolerance=case['size'],age_tolerance=case['age_tolerance'],max_cohorts=case['target'],
        pft_capacity=2,age_tracking=case['tracking'],max_passes=128,**kwargs)


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_native_full_list_traversal_relaxation_and_memories(case):
    initial=inputs(case)
    out=jax.jit(lambda s:run(case,s))(initial)
    assert bool(out.valid)==case['valid']
    if not case['valid']:
        jax.tree.map(np.testing.assert_array_equal,out.inventory,initial)
        assert out.size_tolerance>100.
        return
    summary=case['summary']
    assert int(out.fusions)==summary[0] and int(out.passes)==summary[1]
    np.testing.assert_allclose([out.size_tolerance,out.age_tolerance],summary[2:],rtol=3e-15)
    s=out.inventory;n=int(jnp.sum(s.active))
    assert n==len(case['expected'])
    if n:
        fields=[out.source_index,s.number,s.plants.diameter,s.age,s.plants.carbon.storage,
            s.memory.net_allocation.storage,s.canopy_trim,*s.memory.respiration[:4],
            s.memory.carbon.gross,s.memory.carbon.maintenance,s.memory.conductance,
            s.memory.year_net_uptake[:,0],s.memory.year_net_uptake[:,1]]
        actual=jnp.stack(fields,axis=-1)[:n]
        np.testing.assert_allclose(actual,case['expected'],rtol=3e-14,atol=1e-14)
    assert abs(out.carbon_residual)<1e-12 and abs(out.number_residual)<1e-12


def test_bound_exhaustion_and_bad_geometry_restore_all_memories():
    case=next(c for c in REFERENCE['cases'] if c['name']=='relax size');initial=inputs(case)
    out=fuse_cohorts(initial,analytic_geometry,size_tolerance=case['size'],age_tolerance=.4,
        max_cohorts=1,pft_capacity=2,max_passes=1)
    assert out.exhausted and not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,initial)
    def bad(a,b,p):return analytic_geometry(a,b,p)._replace(valid=jnp.array(False))
    out=fuse_cohorts(initial,bad,size_tolerance=1.,age_tolerance=.4,max_cohorts=4,pft_capacity=2,max_passes=1)
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,initial)


def test_extra_memories_require_explicit_rules_and_follow_recipient_ancestry():
    case=REFERENCE['cases'][0];s=inputs(case)
    identity=jnp.arange(s.active.size,dtype=jnp.int32)
    s=s._replace(memory=s.memory._replace(extra={'identity':identity,'weighted':s.number*4.}))
    with pytest.raises(ValueError,match='extra cohort memories'):run(case,s)
    def extra(a,b,p,geometry):
        return FusionExtra({'identity':a.memory.extra['identity'],
            'weighted':(a.number*a.memory.extra['weighted']+b.number*b.memory.extra['weighted'])/p.number},jnp.array(True))
    out=jax.jit(lambda s:run(case,s,extra_fusion=extra))(s)
    assert out.valid
    np.testing.assert_array_equal(out.inventory.memory.extra['identity'][out.inventory.active],out.source_index[out.inventory.active])
    np.testing.assert_allclose(jnp.sum(out.inventory.memory.extra['weighted']*out.inventory.number),
        jnp.sum(s.memory.extra['weighted']*s.number),rtol=1e-14)


def test_fusion_preserves_current_phenology_conductance_and_trait_l2fr():
    case=REFERENCE['cases'][0];s=inputs(case)
    factors=jnp.linspace(.3,.9,s.active.size)
    s=s._replace(leaf_to_root_ratio=1.+factors,plants=s.plants._replace(
        phenology=s.plants.phenology._replace(leaf_elongation=factors)))
    out=run(case,s)
    assert out.valid
    for actual,original in [(out.inventory.memory.conductance,s.memory.conductance),
        (out.inventory.leaf_to_root_ratio,s.leaf_to_root_ratio),
        (out.inventory.plants.phenology.leaf_elongation,s.plants.phenology.leaf_elongation)]:
        np.testing.assert_array_equal(actual[out.inventory.active],original[out.source_index[out.inventory.active]])


def test_pool_gradient_and_signed_depletion_are_preserved_until_level_two():
    case=REFERENCE['cases'][0];s=inputs(case)
    def value(storage):
        out=run(case,s._replace(plants=s.plants._replace(carbon=s.plants.carbon._replace(storage=storage))))
        return jnp.sum(out.inventory.plants.carbon.storage*out.inventory.number)
    grad=jax.jit(jax.grad(value))(s.plants.carbon.storage)
    np.testing.assert_allclose(grad,s.number,rtol=1e-14,atol=1e-14)
    s=s._replace(plants=s.plants._replace(carbon=s.plants.carbon._replace(storage=-s.number*.01)))
    out=run(case,s)
    assert out.valid and out.inventory.plants.carbon.storage[0]<0.
    assert abs(out.carbon_residual)<1e-12


def test_later_recipient_can_absorb_an_already_visited_taller_donor():
    case=next(c for c in REFERENCE['cases'] if c['name']=='later recipient absorbs earlier donor')
    out=run(case)
    assert out.valid and out.fusions==2
    np.testing.assert_array_equal(out.source_index[out.inventory.active],[1,3])
    np.testing.assert_allclose(out.inventory.number[out.inventory.active],[6.,4.])


def test_full_inventory_fusion_uses_real_native_allometry_and_cap_fallback():
    from test_fusion_geometry import HP,LP,CP,WP
    from gpu_ctsm.demography.fusion_geometry import fuse_geometry
    from gpu_ctsm.biogeochem.allometry import height_allometry
    from gpu_ctsm.biogeophys.vegetation_geometry import crown_area
    case=REFERENCE['cases'][0];s=inputs(case)
    s=s._replace(height=height_allometry(s.plants.diameter,HP,mode=3,active=s.active).value)
    def geometry(a,b,p):
        return fuse_geometry(a.plants.diameter,a.number,b.plants.diameter,b.number,HP,LP,CP,WP,
            .3,0.,p.plants.carbon.structural,p.canopy_trim,a.plants.phenology.leaf_elongation,
            a.plants.phenology.stem_elongation,woody=True,height_mode=3,leaf_mode=4,wood_mode=2)
    out=jax.jit(lambda s:fuse_cohorts(s,geometry,size_tolerance=.3,age_tolerance=.4,
        max_cohorts=8,pft_capacity=2,max_passes=1))(s)
    assert out.valid and out.fusions>0
    def area(s):
        h=height_allometry(s.plants.diameter,HP,mode=3,active=s.active)
        return jnp.sum(crown_area(s.plants.diameter,h,LP,CP,.3,0.,leaf_mode=4,
            active=s.active).value*s.number)
    np.testing.assert_allclose(area(out.inventory),area(s),rtol=2e-12)
    # Both pairs above capped crown diameter use the source mean-DBH fallback.
    s=s._replace(plants=s.plants._replace(diameter=jnp.where(s.active,60.+s.number*5.,0.)),
        height=jnp.where(s.active,height_allometry(70.,HP,mode=3).value,0.))
    out=jax.jit(lambda s:fuse_cohorts(s,geometry,size_tolerance=1.,age_tolerance=.4,
        max_cohorts=8,pft_capacity=2,max_passes=1))(s)
    assert out.valid and out.fusions==3
    np.testing.assert_allclose(out.inventory.plants.diameter[0],75.,rtol=1e-14)


def test_fusion_requires_a_shared_daily_buffer_clock_and_preserves_it_exactly():
    case=REFERENCE['cases'][0];s=inputs(case)
    out=run(case,s)
    assert out.valid
    np.testing.assert_array_equal(out.inventory.memory.carbon.elapsed[out.inventory.active],1000.)
    s=s._replace(memory=s.memory._replace(carbon=s.memory.carbon._replace(
        elapsed=s.memory.carbon.elapsed.at[1].set(1001.))))
    out=run(case,s)
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,s)


def test_host_crown_area_memory_receives_the_native_inverse_receipt():
    from test_fusion_geometry import HP,LP,CP,WP
    from gpu_ctsm.demography.fusion_geometry import fuse_geometry
    from gpu_ctsm.biogeochem.allometry import height_allometry
    from gpu_ctsm.biogeophys.vegetation_geometry import crown_area
    s=inputs(REFERENCE['cases'][0])
    mask=jnp.arange(s.active.size)<2
    s=s._replace(active=mask,height=height_allometry(s.plants.diameter,HP,mode=3,active=mask).value,
        memory=s.memory._replace(extra={'crown_area':jnp.zeros(s.active.size)}))
    def geometry(a,b,p):
        return fuse_geometry(a.plants.diameter,a.number,b.plants.diameter,b.number,HP,LP,CP,WP,
            .3,.25,p.plants.carbon.structural,p.canopy_trim,1.,1.,woody=False,height_mode=3,leaf_mode=2,wood_mode=2)
    def extra(a,b,p,g):return FusionExtra({'crown_area':g.crown_area},jnp.array(True))
    out=jax.jit(lambda s:fuse_cohorts(s,geometry,size_tolerance=1.,age_tolerance=.4,
        max_cohorts=8,pft_capacity=2,max_passes=1,extra_fusion=extra))(s)
    assert out.valid and out.fusions==1
    h=height_allometry(out.inventory.plants.diameter,HP,mode=3,active=out.inventory.active)
    forward=crown_area(out.inventory.plants.diameter,h,LP,CP,.3,.25,leaf_mode=2,
        active=out.inventory.active).value*out.inventory.number
    np.testing.assert_allclose(out.inventory.memory.extra['crown_area'][0],forward[0]/.75,rtol=1e-14)


def test_host_memory_validation_failure_rejects_the_complete_fusion():
    case=REFERENCE['cases'][0];s=inputs(case)
    s=s._replace(memory=s.memory._replace(extra={'value':s.number}))
    def extra(a,b,p,g):return FusionExtra({'value':a.memory.extra['value']},jnp.array(False))
    out=run(case,s,extra_fusion=extra)
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.inventory,s)
