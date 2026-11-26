"""Actual pre-growth mortality/crown snapshots and carried structural memories."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.driver.source_disturbance import (initialize_source_cohort_memory,source_cohort_memory_valid,
    prepare_source_patch_disturbance,fuse_source_cohort_memory,copy_treefall_source_memory)
from gpu_ctsm.driver.source_demography import prepare_source_mortality
from gpu_ctsm.biogeochem.mortality import MortalityParameters
from gpu_ctsm.biogeochem.allometry import height_allometry
from gpu_ctsm.biogeophys.vegetation_geometry import crown_area
from gpu_ctsm.state.demography import PopulationState
from gpu_ctsm.demography.seeds import DefaultSeedBank
from gpu_ctsm.demography.fusion import fuse_cohorts,FusionExtra
from test_treefall_transfer import inputs as transfer_inputs
from test_fusion_geometry import HP,LP,CP
from test_fusion import analytic_geometry
from test_vegetated_land import coupled as host


def inputs():
    patch,receiver,roots,tissue=transfer_inputs()
    s=patch.cohorts
    memory=initialize_source_cohort_memory(s.active.size,host=s.memory.extra)
    patch=patch._replace(cohorts=s._replace(memory=s.memory._replace(extra=memory)))
    allometry=jax.tree.map(lambda x:x[0] if jnp.ndim(x)>0 else x,host.ALL)
    population=PopulationState(s.number,s.age,DefaultSeedBank(patch.litter.seeds.viable[None,:],patch.litter.seeds.germinated[None,:]))
    parameters=MortalityParameters(.1,0.,.2,0.,.5,0.,-5.,0.,9.9e32,0.,9.9e32)
    snapshot=prepare_source_mortality(s.plants,population,allometry,parameters,jnp.ones_like(s.number),roots,
        jnp.array([300.,299.]),jnp.array(290.),jnp.ones_like(s.pft),height_mode=3,leaf_mode=2,active=s.active)
    return patch,snapshot,tissue.woody


def geometry(s):
    h=height_allometry(s.plants.diameter,HP,mode=3,active=s.active)
    return crown_area(s.plants.diameter,h,LP,CP,.3,0.,leaf_mode=2,active=s.active)


def run(patch,snapshot,woody,other=None):
    return prepare_source_patch_disturbance(patch,snapshot,geometry,woody,.8,
        jnp.zeros(3) if other is None else other,jnp.zeros(2),pft_capacity=3)


def test_actual_pre_growth_mortality_and_crown_area_refresh_are_one_atomic_patch_snapshot():
    patch,snapshot,woody=inputs()
    assert snapshot.valid
    out=jax.jit(run)(patch,snapshot,woody)
    assert out.valid
    s=out.patch.cohorts
    assert jnp.all(source_cohort_memory_valid(s.memory.extra,active=s.active,isnew=s.isnew))
    np.testing.assert_allclose(s.memory.extra.mortality.total[s.active],.1,rtol=1e-15)
    expected=geometry(patch.cohorts).value*jnp.where(s.active,s.number,0.)
    np.testing.assert_allclose(out.patch.canopy.crown_area,expected,rtol=1e-15)
    np.testing.assert_allclose(out.rates.rates[0],.8*.1/365.*expected[0]/patch.area,rtol=2e-15)
    jax.tree.map(np.testing.assert_array_equal,s.memory.extra.host,patch.cohorts.memory.extra.host)
    assert not jnp.any(patch.cohorts.memory.extra.mortality_initialized)


def test_snapshot_rejects_post_growth_storage_or_number_and_jointly_caps_other_modes():
    patch,snapshot,woody=inputs()
    grown=patch._replace(cohorts=patch.cohorts._replace(plants=patch.cohorts.plants._replace(
        carbon=patch.cohorts.plants.carbon._replace(storage=patch.cohorts.plants.carbon.storage.at[0].add(.01)))))
    changed=patch._replace(cohorts=patch.cohorts._replace(number=patch.cohorts.number.at[0].add(.01)))
    for initial in (grown,changed):
        out=run(initial,snapshot,woody)
        assert not out.valid
        jax.tree.map(np.testing.assert_array_equal,out.patch,initial)
    capped=run(patch,snapshot,woody,jnp.array([.8,0.,.5]))
    assert capped.valid
    np.testing.assert_allclose(jnp.sum(capped.rates.rates)+jnp.sum(capped.rates.landuse),.999,rtol=2e-15)
    unsupported=run(patch,snapshot,woody,jnp.array([0.,.1,0.]))
    assert not unsupported.valid
    jax.tree.map(np.testing.assert_array_equal,unsupported.patch,patch)


def test_carried_mortality_survives_actual_cohort_fusion_without_recomputation():
    patch,snapshot,woody=inputs();prepared=run(patch,snapshot,woody);assert prepared.valid
    s=prepared.patch.cohorts
    s=s._replace(pft=jnp.where(s.active,0,-1).astype(jnp.int32),
        canopy_layer=jnp.where(s.active,1,0).astype(jnp.int32),
        memory=s.memory._replace(carbon=s.memory.carbon._replace(elapsed=s.active*1000.)))
    rates=s.memory.extra.mortality._replace(total=jnp.arange(s.active.size,dtype=float)+1.)
    s=s._replace(memory=s.memory._replace(extra=s.memory.extra._replace(mortality=rates)))
    def host_memory(a,b,p,g):
        return FusionExtra({'identity':a.memory.extra['identity'],
            'marker':(a.number*a.memory.extra['marker']+b.number*b.memory.extra['marker'])/p.number},jnp.array(True))
    out=jax.jit(lambda s:fuse_cohorts(s,analytic_geometry,size_tolerance=.01,age_tolerance=.4,
        max_cohorts=6,pft_capacity=3,max_passes=1,
        extra_fusion=lambda a,b,p,g:fuse_source_cohort_memory(a,b,p,g,host_fusion=host_memory)))(s)
    assert out.valid and out.fusions==1
    fused=out.inventory
    np.testing.assert_allclose(jnp.sum(jnp.where(fused.active,fused.number*fused.memory.extra.mortality.total,0.)),
        jnp.sum(jnp.where(s.active,s.number*rates.total,0.)),rtol=2e-15)


def test_carried_pre_growth_rate_drives_actual_treefall_using_post_integration_counts():
    from gpu_ctsm.demography.patch_treefall_transfer import donate_treefall_patch
    from gpu_ctsm.demography.mortality import mortality_number_derivative
    from test_treefall_transfer import patch_copy
    patch,snapshot,woody=inputs();prepared=run(patch,snapshot,woody);assert prepared.valid
    _,receiver,roots,tissue=transfer_inputs()
    empty=receiver.cohorts
    receiver=receiver._replace(cohorts=empty._replace(memory=empty.memory._replace(
        extra=initialize_source_cohort_memory(empty.active.size,host=empty.memory.extra))))
    s=prepared.patch.cohorts
    derivative=mortality_number_derivative(snapshot.rates,s.number,s.canopy_layer,woody,.8,1./365.,active=s.active)
    post=s.number+derivative.derivative/365.
    # Explicit current-day carbon change is intentionally after rate capture.
    changed=s._replace(number=post,age=s.age+jnp.where(s.active,1./365.,0.),plants=s.plants._replace(
        carbon=s.plants.carbon._replace(storage=s.plants.carbon.storage+jnp.where(s.active,1.,0.))))
    donor=prepared.patch._replace(cohorts=changed)
    donated=donor.area*prepared.rates.rates[0]
    receiver=receiver._replace(area=donated)
    def host_copy(donor,copies):return FusionExtra(copies.memory.extra,jnp.array(True))
    out=jax.jit(lambda d,r:donate_treefall_patch(d,r,donated,d.cohorts.memory.extra.mortality.total,
        roots,tissue,jnp.full(s.active.shape,.4),pft_capacity=3,disturbance_fraction=.8,understory_death=.3,
        cohort_copy=lambda d,c:copy_treefall_source_memory(d,c,host_copy=host_copy),patch_copy=patch_copy,
        donor_update=lambda d,p:FusionExtra(d.extra,jnp.array(True))))(donor,receiver)
    assert out.valid
    np.testing.assert_allclose(out.counts.dead[0],post[0]*.1/365.*.8,rtol=2e-15)
    assert out.counts.dead[0]!=snapshot.number[0]*.1/365.*.8
    copied=out.receiver.cohorts
    assert jnp.all(source_cohort_memory_valid(copied.memory.extra,active=copied.active,isnew=copied.isnew))
    np.testing.assert_allclose(copied.memory.extra.mortality.total[copied.active],.1,rtol=1e-15)
    np.testing.assert_array_equal(copied.plants.carbon.storage[copied.active],changed.plants.carbon.storage[jnp.array([1,2])])


def test_pre_growth_capture_reverse_derivative_keeps_annual_cap_and_crown_geometry():
    patch,snapshot,woody=inputs()
    def value(rate):
        rates=snapshot.rates._replace(background=jnp.full_like(snapshot.number,rate))
        return run(patch,snapshot._replace(rates=rates),woody).rates.rates[0]
    derivative=jax.jit(jax.grad(value))(.1)
    crown=geometry(patch.cohorts).value[0]*patch.cohorts.number[0]
    np.testing.assert_allclose(derivative,.8/365.*crown/patch.area,rtol=2e-15)
    assert jax.jit(jax.grad(value))(2.)==0.


def test_source_mortality_memory_survives_recruit_insertion_and_new_cohort_fusion():
    from gpu_ctsm.demography.cohorts import insert_recruits
    from gpu_ctsm.demography.mortality_memory import memory_from_natural_rates
    from gpu_ctsm.biogeochem.mortality import MortalityRates
    from test_cohort_insertion import case_inputs
    old,seeds,recruits,heights,recruit_extra=case_inputs(0)
    n=old.active.size
    rates=MortalityRates(jnp.full(n,.1),*(jnp.zeros(n) for _ in range(5)),jnp.ones(n,bool))
    captured=memory_from_natural_rates(rates,active=old.active)
    mem=initialize_source_cohort_memory(n,host=old.memory.extra)._replace(
        mortality=captured.state,mortality_initialized=old.active)
    old=old._replace(memory=old.memory._replace(extra=mem))
    new=initialize_source_cohort_memory(recruits.number.size,host=recruit_extra)
    inserted=insert_recruits(old,seeds,recruits,heights,1,jnp.ones(3),1.,extra=new)
    assert inserted.valid
    s=inserted.inventory
    assert jnp.all(source_cohort_memory_valid(s.memory.extra,active=s.active,isnew=s.isnew))
    assert jnp.all(s.memory.extra.mortality.total[s.isnew]==0.)
    assert not jnp.any(s.memory.extra.mortality_initialized[s.isnew])
    assert jnp.all(jnp.isnan(s.memory.extra.mortality.starvation[s.isnew]))
    # Fuse two new candidates with the same source class, retaining unknown diagnostics.
    s=s._replace(pft=jnp.where(s.isnew&(s.pft<2),0,s.pft))
    def host_memory(a,b,p,g):
        return FusionExtra({'identity':a.memory.extra['identity'],
            'marker':(a.number*a.memory.extra['marker']+b.number*b.memory.extra['marker'])/p.number},jnp.array(True))
    fused=fuse_cohorts(s,analytic_geometry,size_tolerance=.01,age_tolerance=.4,max_cohorts=6,
        pft_capacity=3,max_passes=1,extra_fusion=lambda a,b,p,g:fuse_source_cohort_memory(a,b,p,g,host_fusion=host_memory))
    assert fused.valid and fused.fusions==1
    result=fused.inventory
    assert jnp.all(source_cohort_memory_valid(result.memory.extra,active=result.active,isnew=result.isnew))
    assert jnp.all(result.memory.extra.mortality.total[result.active&result.isnew]==0.)
    assert jnp.all(jnp.isnan(result.memory.extra.mortality.starvation[result.active&result.isnew]))


def test_typed_disturbance_snapshot_and_unknown_cohort_memories_survive_exact_restart(tmp_path):
    from gpu_ctsm.io.checkpoint import save_checkpoint,load_checkpoint
    patch,snapshot,woody=inputs()
    captured=run(patch,snapshot,woody);assert captured.valid
    state={'allocated':patch,'captured':captured,'mortality':snapshot,'woody':woody}
    configuration={'schema':'source-disturbance-memory-v1','days_per_year':365,'logging_enabled':False}
    path=tmp_path/'member.npz'
    save_checkpoint(path,state,configuration)
    restored=load_checkpoint(path,state,configuration)
    jax.tree.map(np.testing.assert_array_equal,restored,state)
    # Both unknown allocation sentinels and populated snapshots retain their
    # full dtype/shape/tree schema; restored capture remains source-consistent.
    repeated=jax.jit(run)(restored['captured'].patch,restored['mortality'],restored['woody'])
    assert repeated.valid
    jax.tree.map(np.testing.assert_array_equal,repeated,captured)
