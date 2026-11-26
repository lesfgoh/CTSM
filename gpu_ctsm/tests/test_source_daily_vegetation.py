"""Actual site/cohort, allocation, litter and exports on the cold source gate."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_environmental_state import initialized
from test_source_environment_record import prepare
from test_environmental_cohort_phenology import setup as phenology_setup
from test_vegetated_land import coupled as host
from gpu_ctsm.driver.source_carbon_phase import cold_source_carbon_phase
from gpu_ctsm.driver.source_daily_vegetation import prepare_source_daily_vegetation,SourceLitterParameters
from gpu_ctsm.driver.phenology import cohort_phenology_from_site
from gpu_ctsm.biogeochem.growth import growth_targets
from gpu_ctsm.biogeochem.litter import cold_fragmenting_litter,litter_total
from gpu_ctsm.biogeochem.fates_gas_boundary import cold_respiration_hold
from gpu_ctsm.biogeochem.fates_npp_boundary import cold_patch_npp
from gpu_ctsm.state.litter import TissueLitterParameters,FragmentationParameters


def setup(*,root_export=False):
    _,memory,p,cp,_=phenology_setup()
    site=initialized().state._replace(phenology=memory,
        litter=jax.tree.map(lambda x:x+.1,cold_fragmenting_litter(4)),
        soil_litter_flux=jnp.zeros((3,4)),respiration_hold=cold_respiration_hold(2),patch_npp=cold_patch_npp(1))
    if root_export:
        from gpu_ctsm.biogeochem.fates_patch_boundary import cold_patch_roots
        site=site._replace(patch_roots=cold_patch_roots(1,4))
    phase=cold_source_carbon_phase(2,0.,1800.).state
    proposal=prepare(site,phase,jnp.array(0))
    tissue=TissueLitterParameters(jnp.ones(2,bool),jnp.full(2,.7),
        jnp.tile(jnp.array([.4,.35,.25]),(2,1)),jnp.tile(jnp.array([.3,.4,.3]),(2,1)),
        jnp.tile(jnp.array([.1,.2,.3,.4]),(2,1)))
    lp=SourceLitterParameters(tissue,FragmentationParameters(jnp.array([.9,.5,.2,.1]),1.7,jnp.array(4)),
        jnp.full(4,.8),jnp.full(4,.7),host.GRID.thickness,jnp.arange(4),.7,.3)
    def controller(s,day):
        def targets(d,el,er,es,active):
            return growth_targets(d,host.ALL._replace(leaf_elongation=el,root_elongation=er,
                stem_elongation=es),height_mode=3,leaf_mode=2,wood_mode=3,active=active)
        return cohort_phenology_from_site(s,day,host.PFT_IDS,cp,targets)
    def run(proposal,rate=1.,full_allocation=True):
        from gpu_ctsm.biogeophys.vegetation_geometry import cohort_geometry
        litter=lp._replace(fragmentation=lp.fragmentation._replace(wood_rate=lp.fragmentation.wood_rate*rate))
        return prepare_source_daily_vegetation(site,proposal,latitude=10.,day_of_year=200,
            site_parameters=p,patch_canopy_area=jnp.ones(1),grid=host.GRID,hydraulics=host.HYDRAULICS,
            pft_root_fraction=host.PFT_ROOTS,max_rooting_index=4,cohort_pft=host.PFT_IDS,
            cohort_controller=controller,targets=host.prepare(site.plants).targets,turnover_parameters=host.TURNOVER,
            cohort_number=host.DENSITY,patch_area=1.,isnew=jnp.zeros(2,bool),litter_parameters=litter,
            phase_two=full_allocation,prepare_allocation=host.prepare,
            growth_allocation=host.grow if full_allocation else None,
            cohort_crown_area=lambda plants:cohort_geometry(plants,host.ALL,host.CROWN,host.AREA,
                .5,50.,jnp.sum(host.WIDTHS),height_mode=3,leaf_mode=2).crown_area*host.DENSITY)
    return site,proposal,run


def test_daily_patch_roots_publish_from_actual_post_allocation_pools_and_geometry():
    site,proposal,run=setup(root_export=True)
    out=jax.jit(run)(proposal)
    assert out.valid and out.candidate.site.patch_roots.valid
    roots=out.candidate.site.patch_roots
    np.testing.assert_allclose(roots.root_fraction[0],jnp.mean(host.PFT_ROOTS,axis=0),rtol=1e-13)
    np.testing.assert_allclose(roots.fine_root_carbon[0],
        jnp.sum(out.stage.state.carbon.fine_root*host.DENSITY)*1000.,rtol=1e-13)
    np.testing.assert_allclose(roots.woody_fraction,1.)
    np.testing.assert_array_equal(site.patch_roots.root_fraction,0.)


def test_cold_partial_daily_dynamics_routes_real_carbon_and_exports():
    site,proposal,run=setup()
    out=jax.jit(run)(proposal)
    assert out.valid and out.candidate.valid
    assert jnp.all(out.stage.valid) and out.litter.valid and out.soil_boundary.valid
    assert out.candidate.site.phenology.model_date==200
    np.testing.assert_array_equal(out.stage.budget.gross,proposal.carbon.daily.gross)
    np.testing.assert_allclose(out.candidate.site.respiration_hold.maintenance,
        proposal.carbon.daily.maintenance*365.)
    np.testing.assert_allclose(out.plant_litter_residual,0.,atol=1e-10)
    np.testing.assert_allclose(out.pending_carbon,0.,atol=1e-12)
    assert litter_total(out.litter.fragmented)>0.
    np.testing.assert_allclose(jnp.sum(out.candidate.site.soil_litter_flux*host.GRID.thickness)*86400./1000.,
        litter_total(out.litter.fragmented),rtol=1e-12)
    # Checkpoint remains unchanged; only the enclosing source record can publish.
    assert site.phenology.model_date==199 and not jnp.any(site.respiration_hold.initialized)


def test_invalid_fragmentation_or_source_window_cannot_publish():
    _,proposal,run=setup()
    assert not jax.jit(run)(proposal,1e6).valid
    assert not run(proposal._replace(valid=jnp.array(False))).valid
    assert not run(proposal._replace(carbon=proposal.carbon._replace(due=jnp.array(False)))).valid


def test_litter_boundary_gradient_matches_independent_finite_difference():
    _,proposal,run=setup()
    value=lambda rate:jnp.sum(run(proposal,rate).soil_boundary.daily_mass)
    derivative=jax.jit(jax.grad(value))(jnp.array(1.))
    eps=1e-5
    np.testing.assert_allclose(derivative,(value(1.+eps)-value(1.-eps))/(2.*eps),rtol=1e-7,atol=1e-12)
    assert derivative>0.


def test_unfinished_allocation_is_explicit_and_prevents_daily_reset():
    _,proposal,run=setup()
    carbon=proposal.carbon._replace(daily=proposal.carbon.daily._replace(gross=jnp.full(2,10.)))
    out=run(proposal._replace(carbon=carbon),full_allocation=False)
    assert jnp.all(out.stage.valid) and jnp.any(out.pending_carbon>0.)
    assert not out.valid and not out.candidate.valid


def test_real_daily_producer_commits_with_source_record_and_rolls_back_on_bgc_failure(monkeypatch):
    # Physical and BGC producers are controlled here; daily vegetation is real.
    from test_source_record_runner import setup as runner_setup
    for bio_valid in [True,False]:
        site,_,daily=setup()
        initial,run=runner_setup(monkeypatch,initial_site=site,bio_valid=bio_valid,
            dynamics_callback=lambda s,p:daily(p).candidate)
        out=jax.jit(run)(initial,1800.)
        assert bool(out.committed)==bio_valid
        if bio_valid:
            assert out.checkpoint.site.phenology.model_date==200
            assert out.checkpoint.site.clock.step==1
            assert out.checkpoint.ledger.elapsed==0.
            assert jnp.all(out.checkpoint.site.respiration_hold.initialized)
            assert jnp.any(out.checkpoint.site.soil_litter_flux>0.)
        else:
            jax.tree.map(np.testing.assert_array_equal,out.checkpoint,initial)


def test_demographic_growth_matches_daily_allocation_for_same_cohort_traits():
    from gpu_ctsm.driver.source_daily_vegetation import grow_demographic_patch
    from test_patch_pair import inputs

    site, proposal, run = setup()
    daily = run(proposal)
    _, _, _, cp, _ = phenology_setup()
    patch, _ = inputs()
    cohorts = jax.tree.map(lambda x: x[:2], patch.cohorts)
    cohorts = cohorts._replace(plants=site.plants, pft=host.PFT_IDS,
        canopy_trim=jnp.broadcast_to(host.ALL.canopy_trim, (2,)),
        leaf_to_root_ratio=jnp.broadcast_to(1. / host.ALL.root_to_leaf, (2,)))
    patch = patch._replace(cohorts=cohorts)

    def controller(plants, day):
        def targets(d, el, er, es, active):
            return growth_targets(d, host.ALL._replace(leaf_elongation=el,
                root_elongation=er, stem_elongation=es), height_mode=3,
                leaf_mode=2, wood_mode=3, active=active)
        return cohort_phenology_from_site(plants, day, host.PFT_IDS, cp, targets)

    def grow(p):
        return grow_demographic_patch(p, proposal.carbon, daily.phenology, host.ALL,
            host.REPRO, host.TURNOVER, controller, woody=True,
            height_mode=3, leaf_mode=2, wood_mode=3)

    stage, height = jax.jit(grow)(patch)
    assert jnp.all(stage.valid) and jnp.all(height > 0.)
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-13, atol=1e-14),
                 stage.state, daily.stage.state)
