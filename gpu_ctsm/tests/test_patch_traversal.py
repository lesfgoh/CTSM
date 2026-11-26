"""Complete native patch-loop control with held and actual cohort producers."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.patch_traversal import fuse_patches
from gpu_ctsm.demography.patch_fusion import PatchCohortFusion,fuse_patch_cohorts
from gpu_ctsm.demography.canopy import CanopyMemory
from gpu_ctsm.demography.fusion import FusionExtra
from gpu_ctsm.demography.patch_profile import patch_size_profile
from test_patch_pair import inputs,extra

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/patch_traversal_reference.json').read_text())


def initial(case):
    base,_=inputs(capacity=8);points=[]
    for i in range(6):
        used=i<len(case['density'])
        c=base.cohorts
        m=(jnp.arange(8)==0)&used
        carbon=jax.tree.map(lambda x:jnp.zeros_like(x),c.plants.carbon)
        carbon=carbon._replace(leaf=carbon.leaf.at[0,0].set(.1),storage=carbon.storage.at[0].set(.2),
            structural=carbon.structural.at[0].set(case['density'][i] if used else 0.))
        c=c._replace(active=m,number=m*1.,height=m*5.,pft=jnp.where(m,0,-1).astype(jnp.int32),
            plants=c.plants._replace(diameter=m*5.,carbon=carbon),memory=c.memory._replace(
                carbon=c.memory.carbon._replace(elapsed=m*1000.)))
        p=base._replace(identifier=jnp.array(i+1,jnp.int32),active=jnp.array(used),area=jnp.array(1. if used else 0.),
            age=jnp.array(float(case['age'][i]) if used else 0.),landuse=jnp.array(case['landuse'][i] if used else 0,jnp.int32),
            nocomp_label=jnp.array(case['labels'][i] if used else 0,jnp.int32),cohorts=c,
            canopy=CanopyMemory(m*.1,m*1.),litter=jax.tree.map(jnp.zeros_like,base.litter))
        points.append(p)
    return jax.tree.map(lambda *x:jnp.stack(x),*points)


def held_cohorts(p,shift):
    def remap(p):
        c=p.cohorts;m=c.active
        return p._replace(cohorts=c._replace(height=jnp.where(m,200.,c.height),
            plants=c.plants._replace(diameter=jnp.where(m,200.,c.plants.diameter))))
    p=jax.lax.cond(shift,remap,lambda p:p,p)
    return PatchCohortFusion(p,jnp.array(0,jnp.int32),jnp.array(False),jnp.array(True))


def run(s,tolerance,shift,*,limits,nocomp,max_passes=128):
    return fuse_patches(s,lambda p:held_cohorts(p,shift),pft_capacity=3,maxpatches_by_landuse=limits,
        profile_tolerance=tolerance,site_area=10.,nocomp=nocomp,max_passes=max_passes,patch_extra=extra)


compiled=jax.jit(run,static_argnames=('limits','nocomp','max_passes'))


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_full_native_patch_traversal_pointer_advances_tolerance_resets_and_profile_cache(case):
    s=initial(case)
    out=compiled(s,jnp.array(case['tolerance']),jnp.array(case['shift']),limits=tuple(case['limits']),nocomp=case['nocomp'])
    assert bool(out.valid)==case['valid']
    if not case['valid']:
        jax.tree.map(np.testing.assert_array_equal,out.patches,s)
        if case['failure']=='tolerance >100':assert out.profile_tolerance>100. and not out.exhausted
        return
    expected=case['summary']
    np.testing.assert_allclose([*out.passes,out.patch_fusions,out.profile_tolerance,out.primary_fraction_residual],expected,rtol=1e-13,atol=2e-16)
    np.testing.assert_array_equal(out.merge_trace[:int(out.patch_fusions)],jnp.asarray(case['trace']).reshape(-1,2))
    p=out.patches;m=p.active
    fields=jnp.stack((p.identifier,p.area,p.age,p.landuse),axis=-1)
    rows=jnp.concatenate((fields,out.profiles.reshape(6,18)),axis=-1)[m]
    np.testing.assert_allclose(rows,jnp.asarray(case['expected']).reshape(-1,22),rtol=2e-13,atol=1e-14)
    assert abs(out.area_residual)<1e-12 and abs(out.number_residual)<1e-12 and abs(out.carbon_residual)<1e-10


def test_bound_exhaustion_and_late_memory_failure_restore_entire_site_and_cache():
    case=next(c for c in REFERENCE['cases'] if c['name']=='relax and reset')
    s=initial(case);cache=jnp.full((6,3,6),123.)
    out=fuse_patches(s,lambda p:held_cohorts(p,False),pft_capacity=3,maxpatches_by_landuse=(1,8),
        profile_tolerance=.1,site_area=10.,max_passes=1,patch_extra=extra,initial_profiles=cache)
    assert not out.valid and out.exhausted
    jax.tree.map(np.testing.assert_array_equal,out.patches,s)
    np.testing.assert_array_equal(out.profiles,cache)
    case=REFERENCE['cases'][0];s=initial(case)
    def bad(a,b,p,w):return FusionExtra(a.extra,jnp.array(False))
    out=fuse_patches(s,lambda p:held_cohorts(p,False),pft_capacity=3,maxpatches_by_landuse=(8,8),
        profile_tolerance=.1,site_area=10.,max_passes=1,patch_extra=bad)
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.patches,s)


def test_source_profile_cache_is_not_refreshed_after_last_cohort_producer():
    case=next(c for c in REFERENCE['cases'] if c['name']=='cached profile before cohort fusion')
    out=compiled(initial(case),jnp.array(.1),jnp.array(True),limits=(8,8),nocomp=False)
    assert out.valid and out.patch_fusions==2
    p=jax.tree.map(lambda x:x[0],out.patches);c=p.cohorts
    actual=patch_size_profile(c.plants.diameter,c.number,c.plants.carbon.structural,c.pft,p.area,pft_capacity=3,active=c.active)
    assert actual.valid
    assert out.profiles[0,0,0]>0. and actual.value[0,0]==0.


def test_actual_crown_cohort_producer_runs_inside_native_patch_traversal():
    from test_fusion_geometry import HP,LP,CP,WP
    from gpu_ctsm.demography.fusion_geometry import fuse_geometry
    from gpu_ctsm.biogeochem.allometry import height_allometry
    from gpu_ctsm.biogeophys.vegetation_geometry import crown_area
    case=REFERENCE['cases'][0];s=initial(case)
    c=s.cohorts
    h=height_allometry(c.plants.diameter,HP,mode=3,active=c.active)
    a=crown_area(c.plants.diameter,h,LP,CP,.3,0.,leaf_mode=2,active=c.active)
    s=s._replace(cohorts=c._replace(height=h.value),canopy=CanopyMemory(a.value*c.number,s.canopy.yesterday_layer))
    def geometry(a,b,p):
        return fuse_geometry(a.plants.diameter,a.number,b.plants.diameter,b.number,HP,LP,CP,WP,.3,0.,
            p.plants.carbon.structural,p.canopy_trim,a.plants.phenology.leaf_elongation,
            a.plants.phenology.stem_elongation,woody=True,height_mode=3,leaf_mode=2,wood_mode=2)
    def memory(a,b,p,g):
        return FusionExtra({'identity':a.memory.extra['identity'],'marker':
            (a.number*a.memory.extra['marker']+b.number*b.memory.extra['marker'])/p.number},jnp.array(True))
    def cohorts(p):return fuse_patch_cohorts(p,geometry,pft_capacity=3,size_tolerance=.1,
        age_tolerance=.4,max_cohorts=8,max_passes=1,extra_fusion=memory)
    out=jax.jit(lambda s:fuse_patches(s,cohorts,pft_capacity=3,maxpatches_by_landuse=(8,8),
        profile_tolerance=.1,site_area=10.,max_passes=1,patch_extra=extra))(s)
    assert out.valid and out.patch_fusions==3 and out.cohort_fusions==3
    assert jnp.sum(out.patches.active)==1 and jnp.sum(out.patches.cohorts.active[0])==1
    np.testing.assert_allclose(out.patches.cohorts.number[0,0],4.,rtol=1e-14)
    np.testing.assert_allclose(out.patches.canopy.crown_area[0,0],26.,rtol=1e-14)
    assert abs(out.carbon_residual)<1e-10


def test_inactive_nan_payloads_and_whole_traversal_reverse_gradient():
    from gpu_ctsm.biogeochem.turnover import active_pools,carbon_total
    from gpu_ctsm.biogeochem.litter import litter_total
    s=initial(REFERENCE['cases'][0]);m=s.active
    def poison(x):
        mask=m.reshape((m.size,)+(1,)*(x.ndim-1))
        return jnp.where(mask,x,jnp.nan) if jnp.issubdtype(x.dtype,jnp.floating) else x
    s=jax.tree.map(poison,s)
    out=compiled(s,jnp.array(.1),jnp.array(False),limits=(8,8),nocomp=False,max_passes=1)
    assert out.valid and out.patch_fusions==3 and jnp.isfinite(out.carbon_residual)
    def value(storage):
        altered=s._replace(cohorts=s.cohorts._replace(plants=s.cohorts.plants._replace(
            carbon=s.cohorts.plants.carbon._replace(storage=storage))))
        result=run(altered,jnp.array(.1),jnp.array(False),limits=(8,8),nocomp=False,max_passes=1).patches
        def one(p):
            c=p.cohorts
            return jax.lax.cond(p.active,lambda p:jnp.sum(carbon_total(active_pools(c.plants.carbon,c.active))*jnp.where(c.active,c.number,0.))
                +p.area*litter_total(p.litter.pools),lambda p:jnp.array(0.),p)
        return jnp.sum(jax.lax.map(one,result))
    gradient=jax.jit(jax.grad(value))(s.cohorts.plants.carbon.storage)
    expected=jnp.where(s.active[:,None]&s.cohorts.active,s.cohorts.number,0.)
    np.testing.assert_allclose(gradient,expected,rtol=1e-12,atol=1e-12)


def test_late_real_history_clock_failure_undoes_an_earlier_successful_patch_merge():
    from gpu_ctsm.demography.patch_fusion import fuse_patch_pair
    s=initial(REFERENCE['cases'][0])
    temperature=s.extra['temperature']._replace(index=s.extra['temperature'].index.at[2].set(4))
    leaf=s.litter.pools.leaf.at[:4].set(jnp.arange(1.,5.)[:,None]*.01)
    seeds=s.litter.seeds._replace(viable=s.litter.seeds.viable.at[:4].set(jnp.arange(1.,5.)[:,None]*.1))
    s=s._replace(extra={**s.extra,'temperature':temperature},
        litter=s.litter._replace(pools=s.litter.pools._replace(leaf=leaf),seeds=seeds))
    first=jax.tree.map(lambda x:x[0],s);second=jax.tree.map(lambda x:x[1],s)
    prefix=fuse_patch_pair(second,first,pft_capacity=3,extra_fusion=extra)
    assert prefix.valid  # First native trace edge (1 -> 2) really commits locally.
    out=compiled(s,jnp.array(.1),jnp.array(False),limits=(8,8),nocomp=False,max_passes=1)
    assert not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.patches,s)
