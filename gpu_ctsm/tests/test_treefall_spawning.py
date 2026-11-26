"""Grouped treefall spawning with actual count/litter/cleanup producers."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.demography.patch_spawning import spawn_treefall,CreatedPatch
from gpu_ctsm.demography.patch_treefall_transfer import donate_treefall_patch
from gpu_ctsm.demography.patch_spawn_cleanup import cleanup_spawn_patch
from gpu_ctsm.demography.fusion import FusionExtra
from gpu_ctsm.demography.canopy import CanopyMemory
from test_treefall_transfer import inputs as donor_inputs,cohort_copy,patch_copy
from test_patch_spawn_cleanup import mapping,memory
from test_fusion import analytic_geometry


def inputs(capacity=3):
    donor,_,_,_=donor_inputs()
    donor=donor._replace(nocomp_label=jnp.array(-9999,jnp.int32))
    young=donor._replace(identifier=jnp.array(12,jnp.int32),age=jnp.array(20.),
        extra={**donor.extra,'temperature':donor.extra['temperature']._replace(mean=jnp.array(280.))})
    older=donor._replace(age=jnp.array(40.))
    empty=jax.tree.map(jnp.zeros_like,donor)._replace(active=jnp.array(False))
    return jax.tree.map(lambda *x:jnp.stack(x),young,older,*([empty]*(capacity-2)))


def create_factory(template):
    def create(area,landuse,label,identifier):
        cohorts=jax.tree.map(jnp.zeros_like,template.cohorts)
        cohorts=cohorts._replace(pft=jnp.full_like(cohorts.pft,-1))
        patch=template._replace(identifier=identifier,active=jnp.array(True),area=area,age=jnp.array(0.),
            anthropogenic_age=jnp.array(-1e36),landuse=jnp.asarray(landuse,jnp.int32),
            nocomp_label=jnp.asarray(label,jnp.int32),layers=jnp.array(1,jnp.int32),zstar=jnp.array(0.),
            cohorts=cohorts,canopy=jax.tree.map(jnp.zeros_like,template.canopy),
            litter=jax.tree.map(jnp.zeros_like,template.litter))
        return CreatedPatch(patch,jnp.array(True))
    return create


def transfer(donor,receiver,area):
    roots,tissue=mapping(donor.cohorts)
    # The source lower grass fixture is represented by PFT 1.
    tissue=tissue._replace(woody=donor.cohorts.pft!=1)
    return donate_treefall_patch(donor,receiver,area,jnp.full(donor.cohorts.active.shape,.1),roots,tissue,
        jnp.full(donor.cohorts.active.shape,.4),pft_capacity=3,disturbance_fraction=.8,understory_death=.3,
        cohort_copy=cohort_copy,patch_copy=patch_copy,donor_update=lambda d,p:FusionExtra(d.extra,jnp.array(True)))


def cleanup(patch):
    return cleanup_spawn_patch(patch,analytic_geometry,mapping,pft_capacity=3,nclmax=2,
        size_tolerance=.01,age_tolerance=.4,max_cohorts=6,max_fusion_passes=1,extra_fusion=memory)


def run(site,rates=None,cleanup_step=cleanup,create=None):
    template=jax.tree.map(lambda x:x[0],site)
    return spawn_treefall(site,jnp.where(site.active,.2,0.) if rates is None else rates,
        create_factory(template) if create is None else create,transfer,cleanup_step,pft_capacity=3,n_landuse=1,
        site_area=200.,next_identifier=jnp.array(20,jnp.int32))


def test_actual_group_spawning_sums_youngest_first_transfers_oldest_first_and_cleans_new_patch():
    site=inputs();out=jax.jit(run)(site)
    assert out.valid and out.groups_created==1 and out.next_identifier==21
    assert not out.patch_overflow and not out.cohort_overflow
    np.testing.assert_array_equal(out.patches.identifier,[20,12,11])
    np.testing.assert_allclose(out.patches.area,[40.,80.,80.],rtol=1e-15)
    np.testing.assert_array_equal(out.donor_trace[0],[-1,11,12])
    np.testing.assert_array_equal(out.donor_area_trace[0],[0.,20.,20.])
    np.testing.assert_allclose(out.donated_area,[40.],rtol=1e-15)
    assert out.patches.extra['temperature'].mean[0]==280.
    assert jnp.sum(out.patches.cohorts.active[0])==2  # native actual cohort fusion
    assert jnp.all(out.patches.canopy.yesterday_layer[0][out.patches.cohorts.active[0]]==1.)
    assert jnp.all(out.rates==0.) and abs(out.carbon_residual)<1e-8
    assert out.impact_diagnostics.valid
    np.testing.assert_allclose(jnp.sum(out.impact_diagnostics.rate),2.*3.*.2*.3*365.,rtol=1e-15)
    np.testing.assert_array_equal(out.impact_pft[0,1,:3],site.cohorts.pft[1,:3])
    np.testing.assert_array_equal(out.impact_pft[0,2,:3],site.cohorts.pft[0,:3])
    assert jnp.all(out.impact_pft[0,0]==-1)
    assert jnp.sum(out.litter_diagnostics.leaf)>0. and jnp.sum(out.litter_diagnostics.root)>0.
    np.testing.assert_array_equal(out.patch_numbers,[3,2,1])

    from types import SimpleNamespace
    from gpu_ctsm.driver.source_patch_dynamics import remap_patch_vegetation_memory
    from gpu_ctsm.state.hydrology import CanopyWater
    from gpu_ctsm.state.vegetation import PatchVegetationMemory

    memory = PatchVegetationMemory(jnp.zeros_like(site.cohorts.number), jnp.zeros(3),
        jnp.array([300., 290., 288.15]),
        canopy_water=CanopyWater(jnp.array([.2, .6, 0.]), jnp.zeros(3)))
    none = SimpleNamespace(merge_trace=jnp.full((1, 2), -1))
    structure = SimpleNamespace(spawning=out, fusion=none, termination=none)
    mapped, valid, _ = remap_patch_vegetation_memory(memory, site, structure, out.patches)
    assert valid
    np.testing.assert_allclose(mapped.canopy_water.liquid, [.4, .2, .6])
    np.testing.assert_allclose(mapped.temperature, [295., 300., 290.])

    final = out.patches._replace(area=jnp.array([0., 120., 80.]),
                                 active=jnp.array([False, True, True]))
    structure.fusion = SimpleNamespace(merge_trace=jnp.array([[20, 12]]))
    mapped, valid, _ = remap_patch_vegetation_memory(memory, site, structure, final)
    assert valid
    np.testing.assert_allclose(mapped.canopy_water.liquid, [0., 4. / 15., .6])


def test_zero_area_noop_and_patch_capacity_failure_restore_original_site():
    site=inputs();out=run(site,jnp.zeros(3))
    assert out.valid and out.groups_created==0 and out.next_identifier==20
    jax.tree.map(np.testing.assert_array_equal,out.patches,site)
    full=inputs(capacity=2);failed=run(full)
    assert not failed.valid and failed.patch_overflow and failed.groups_created==0
    jax.tree.map(np.testing.assert_array_equal,failed.patches,full)
    np.testing.assert_allclose(failed.rates,.2,rtol=1e-15)
    assert failed.next_identifier==20


def test_late_second_donor_failure_restores_first_donor_and_all_receiver_transfers():
    site=inputs()
    def fail(patch):
        result=cleanup(patch)
        return result._replace(valid=result.valid&(patch.identifier!=12))
    failed=run(site,cleanup_step=fail)
    assert not failed.valid and not failed.patch_overflow
    np.testing.assert_array_equal(failed.donor_trace[0],[-1,11,12])
    jax.tree.map(np.testing.assert_array_equal,failed.patches,site)
    assert failed.groups_created==0 and failed.resize_error==0. and failed.dead_number==0.
    assert not failed.impact_diagnostics.valid and jnp.all(failed.impact_pft==-1)
    assert all(jnp.all(x==0.) for x in failed.litter_diagnostics)
    assert all(jnp.all(x==0.) for x in failed.impact_diagnostics[:3])


def test_actual_multiple_landuse_groups_preserve_native_pseudoage_order_and_separate_histories():
    site=inputs(capacity=4)
    site=site._replace(landuse=site.landuse.at[0].set(2))
    template=jax.tree.map(lambda x:x[0],site)
    out=jax.jit(lambda s:spawn_treefall(s,jnp.where(s.active,.2,0.),create_factory(template),transfer,cleanup,
        pft_capacity=3,n_landuse=2,site_area=200.,next_identifier=jnp.array(20,jnp.int32)))(site)
    assert out.valid and out.groups_created==2 and out.next_identifier==22
    np.testing.assert_array_equal(out.patches.identifier,[21,12,20,11])
    np.testing.assert_array_equal(out.patches.landuse,[2,2,1,1])
    np.testing.assert_allclose(out.patches.area,[20.,80.,20.,80.],rtol=1e-15)
    np.testing.assert_allclose(out.donated_area,[20.,20.],rtol=1e-15)
    assert out.patches.extra['temperature'].mean[0]==280.
    assert out.patches.extra['temperature'].mean[2]==site.extra['temperature'].mean[1]
    assert abs(out.number_residual)<1e-12 and abs(out.carbon_residual)<1e-8


def test_actual_nocomp_groups_include_empty_zero_label_and_keep_pft_identities_separate():
    site=inputs(capacity=4)
    site=site._replace(nocomp_label=jnp.array([2,1,0,0],jnp.int32))
    template=jax.tree.map(lambda x:x[0],site)
    out=jax.jit(lambda s:spawn_treefall(s,jnp.where(s.active,.2,0.),create_factory(template),transfer,cleanup,
        pft_capacity=3,n_landuse=1,site_area=200.,next_identifier=jnp.array(20,jnp.int32),nocomp=True))(site)
    assert out.valid and out.groups_created==2
    np.testing.assert_array_equal(out.patches.identifier,[21,12,20,11])
    np.testing.assert_array_equal(out.patches.nocomp_label,[2,2,1,1])
    np.testing.assert_allclose(out.donated_area,[0.,20.,20.,0.],rtol=1e-15)
    assert abs(out.number_residual)<1e-12 and abs(out.carbon_residual)<1e-8


def test_whole_spawning_reverse_derivative_matches_donated_surviving_storage():
    site=inputs();old=site.cohorts.plants.carbon.storage
    def value(storage):
        s=site._replace(cohorts=site.cohorts._replace(plants=site.cohorts.plants._replace(
            carbon=site.cohorts.plants.carbon._replace(storage=old.at[0].set(storage)))))
        out=run(s).patches.cohorts
        return jnp.sum(jnp.where(out.active[0],out.number[0]*out.plants.carbon.storage[0],0.))
    derivative=jax.jit(jax.grad(value))(old[0])
    expected=jnp.zeros_like(old[0]).at[1].set(site.cohorts.number[0,1]*.2*.7).at[2].set(site.cohorts.number[0,2]*.2)
    np.testing.assert_allclose(derivative,expected,rtol=1e-12,atol=1e-14)


def test_actual_spawning_copies_complete_fixed_ema_and_trs_histories_from_last_donor():
    from gpu_ctsm.demography.patch_history import initialize_patch_histories,copy_patch_histories
    from gpu_ctsm.biogeochem.exponential_summary import update_exponential
    from test_patch_history import definitions
    site=inputs();defs=definitions(True)
    base=initialize_patch_histories(defs,3,10800.).state
    young=base._replace(longterm=update_exponential(base.longterm,280.).state)
    old=base._replace(longterm=update_exponential(update_exponential(base.longterm,300.).state,310.).state)
    stacked=jax.tree.map(lambda a,b,c:jnp.stack((a,b,c)),young,old,base)
    site=site._replace(extra={'histories':stacked})
    template=jax.tree.map(lambda x:x[0],site)
    def create(area,landuse,label,identifier):
        created=create_factory(template)(area,landuse,label,identifier)
        histories=initialize_patch_histories(defs,3,10800.)
        return CreatedPatch(created.patch._replace(extra={'histories':histories.state}),created.valid&histories.valid)
    def copied(donor,receiver,proposal):
        receipt=copy_patch_histories(receiver.extra['histories'],donor.extra['histories'])
        return FusionExtra({'histories':receipt.state},receipt.valid)
    def move(donor,receiver,area):
        roots,tissue=mapping(donor.cohorts)
        tissue=tissue._replace(woody=donor.cohorts.pft!=1)
        return donate_treefall_patch(donor,receiver,area,jnp.full(donor.cohorts.active.shape,.1),roots,tissue,
            jnp.full(donor.cohorts.active.shape,.4),pft_capacity=3,disturbance_fraction=.8,understory_death=.3,
            cohort_copy=cohort_copy,patch_copy=copied,donor_update=lambda d,p:FusionExtra(d.extra,jnp.array(True)))
    out=jax.jit(lambda s:spawn_treefall(s,jnp.where(s.active,.2,0.),create,move,cleanup,pft_capacity=3,
        n_landuse=1,site_area=200.,next_identifier=jnp.array(20,jnp.int32)))(site)
    assert out.valid and out.groups_created==1
    result=jax.tree.map(lambda x:x[0],out.patches.extra['histories'])
    jax.tree.map(np.testing.assert_array_equal,result,young)
    assert result.longterm.index==2 and old.longterm.index==3
