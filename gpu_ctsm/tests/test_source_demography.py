"""Actual growth/allocation -> source-ordered population/litter/seed receipts."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_source_daily_vegetation import setup as daily_setup
from test_vegetated_land import coupled as host
from gpu_ctsm.biogeochem.mortality import MortalityRates,MortalityParameters
from gpu_ctsm.demography.seeds import DefaultSeedBank
from gpu_ctsm.driver.source_demography import prepare_source_population,SourceSeedParameters,prepare_source_mortality
from gpu_ctsm.state.demography import PopulationState
from gpu_ctsm.state.litter import TissueLitterParameters


def setup():
    site,proposal,daily=daily_setup()
    grown=daily(proposal)
    population=PopulationState(host.DENSITY,jnp.array([20.,10.]),
        DefaultSeedBank(jnp.array([[.03,.04]]),jnp.array([[.01,.02]])))
    tissue=TissueLitterParameters(jnp.ones(2,bool),jnp.full(2,.7),
        jnp.array([[.4,.35,.25],[.4,.35,.25]]),jnp.array([[.3,.4,.3],[.3,.4,.3]]),
        jnp.tile(jnp.array([.1,.2,.3,.4]),(2,1)))
    parameters=SourceSeedParameters(jnp.array([2.,3.]),jnp.array([4.,5.]),
        tissue.leaf_chemistry,jnp.array([.2,.7]),jnp.array([.01,.02]),jnp.zeros(2),jnp.array([.1,.2]),.3)
    def run(rate=.1,seed_decay=1.,layer=1):
        mortality=MortalityRates(jnp.full(2,rate),*(jnp.zeros(2) for _ in range(5)),jnp.ones(2,bool))
        return prepare_source_population(population,grown.stage,mortality,cohort_pft=host.PFT_IDS,
            canopy_layer=jnp.full(2,layer),patch_area=1.,root_fraction=host.PFT_ROOTS,
            tissue_parameters=tissue,seed_parameters=parameters._replace(decay_rate=parameters.decay_rate*seed_decay),
            surface_profile=grown.soil_boundary.surface_profile,leaf_habit=grown.phenology.habit,
            cold_status=grown.phenology.state.cold_status,drought_status=grown.phenology.state.drought_status,
            dispersal=True)
    return site,population,grown,run


def test_actual_allocation_then_seed_and_litter_fluxes_then_count_decline():
    site,old,grown,run=setup();out=jax.jit(run)()
    assert grown.valid and out.valid
    assert not out.disturbance_resolved
    assert jnp.all(out.population.number<old.number)
    np.testing.assert_array_equal(out.plants.carbon.reproduction,0.)
    np.testing.assert_array_equal(out.plants.carbon.storage,grown.stage.state.carbon.storage)
    np.testing.assert_allclose(out.release.released,grown.stage.state.carbon.reproduction)
    np.testing.assert_allclose(out.population.age,old.age+1./365.)
    np.testing.assert_allclose(out.rain.dying_storage,jnp.array([.2,.7])*
        grown.stage.state.carbon.storage*out.death.dead_number,rtol=1e-13)
    assert abs(out.carbon_residual)<1e-10
    # The PFT seed ledger and source cohort checkpoint were only proposed.
    np.testing.assert_array_equal(old.seeds.viable,[[.03,.04]])


def test_understory_has_no_patch_demand_and_invalid_seed_stage_restores_population():
    _,old,grown,run=setup()
    accepted=jax.jit(run)(.1,1.,2)
    assert accepted.valid and accepted.disturbance_resolved
    assert jnp.all(accepted.death.dead_number>run().death.dead_number)
    rejected=jax.jit(run)(.1,1e6,1)
    assert not rejected.valid
    jax.tree.map(np.testing.assert_array_equal,rejected.population,old)
    jax.tree.map(np.testing.assert_array_equal,rejected.plants,grown.stage.state)


def test_full_seed_population_journal_parameter_gradient_matches_finite_difference():
    _,_,_,run=setup()
    objective=lambda rate:jnp.sum(run(rate).population.seeds.viable)+jnp.sum(run(rate).population.number)
    derivative=jax.jit(jax.grad(objective))(.1);epsilon=1e-4
    np.testing.assert_allclose(derivative,(objective(.1+epsilon)-objective(.1-epsilon))/(2*epsilon),rtol=2e-7,atol=1e-10)
    assert jnp.isfinite(derivative) and abs(derivative)>0.


def test_pre_growth_mortality_snapshot_uses_flushed_targets_and_holds_old_counts_and_age():
    site,population,grown,_=setup()
    parameters=MortalityParameters(.02,.1,.2,.3,.5,.2,-5.,.1,9.9e32,.05,9.9e32)
    prepare=lambda plants:prepare_source_mortality(plants,population,host.ALL,parameters,jnp.array([.1,.9]),
        host.PFT_ROOTS,site.land.land.soil.temperature,site.land.auxiliary.temperature_summary.mean,
        jnp.array([4,1]),height_mode=3,leaf_mode=2)
    snapshot=jax.jit(prepare)(site.plants)
    assert snapshot.valid
    np.testing.assert_array_equal(snapshot.number,population.number)
    np.testing.assert_array_equal(snapshot.age,population.age)
    np.testing.assert_array_equal(snapshot.storage,site.plants.carbon.storage)
    # A leafless current canopy still uses fully flushed allometric leaf C.
    leafless=site.plants._replace(carbon=site.plants.carbon._replace(leaf=jnp.zeros_like(site.plants.carbon.leaf)))
    changed=prepare(leafless)
    np.testing.assert_array_equal(changed.rates.starvation,snapshot.rates.starvation)


def test_population_patch_integrates_actual_death_and_rolls_back_failed_fragmentation():
    from gpu_ctsm.driver.source_demography import integrate_population_patch
    from gpu_ctsm.demography.cohorts import empty_cohort_inventory
    from gpu_ctsm.biogeochem.litter import LitterInput, cold_fragmenting_litter
    from gpu_ctsm.state.litter import FragmentationParameters
    from test_patch_pair import inputs as patches

    site, old, grown, run = setup()
    result = run()
    patch, _ = patches()
    s = empty_cohort_inventory(2, site.plants.carbon.leaf.shape[-1], 2)
    mask = jnp.ones(2, bool)
    height = jnp.array([10., 5.])
    hold = s.memory.respiration._replace(initialized=mask)
    s = s._replace(plants=site.plants, number=old.number, age=old.age, height=height,
                   active=mask, pft=host.PFT_IDS, canopy_layer=jnp.ones(2, jnp.int32),
                   crown_damage=jnp.ones(2, jnp.int32), leaf_to_root_ratio=jnp.ones(2),
                   memory=s.memory._replace(respiration=hold))
    zero = cold_fragmenting_litter(result.death.litter.pools.root.shape[-1])
    stock = jax.tree.map(lambda x: x + 1., zero)
    rain = jnp.zeros(2)
    litter = patch.litter._replace(pools=stock, incoming=zero, fragmented=zero,
        seeds=jax.tree.map(lambda x: x[0], old.seeds), seed_local=rain,
        seed_external=rain, seed_decay=DefaultSeedBank(rain, rain), germination=rain)
    patch = patch._replace(cohorts=s, litter=litter, area=jnp.array(1.),
                            canopy=jax.tree.map(lambda x: x[:2], patch.canopy))
    living = LitterInput(zero, jnp.array(0.), jnp.array(0.), jnp.array(True))
    scalar = jnp.ones_like(zero.root[0])
    def advance(rate):
        return integrate_population_patch(patch, result, living, height, hold,
            s.memory.net_allocation, FragmentationParameters(jnp.full(4, rate), rate,
            jnp.array(scalar.size)), scalar, scalar, pft_capacity=2)
    out = jax.jit(advance)(.1)
    assert out.valid
    np.testing.assert_array_equal(out.patch.cohorts.number, result.population.number)
    np.testing.assert_array_equal(out.patch.litter.seeds.viable, result.bank.state.viable[0])
    np.testing.assert_allclose(out.patch.litter.pools.leaf,
        stock.leaf + result.death.litter.pools.leaf - stock.leaf * .1 / 365.)
    from gpu_ctsm.driver.source_demography import advance_population_patch

    tissue = TissueLitterParameters(jnp.ones(2, bool), jnp.full(2, .7),
        jnp.tile(jnp.array([.4, .35, .25]), (2, 1)),
        jnp.tile(jnp.array([.3, .4, .3]), (2, 1)),
        jnp.tile(jnp.array([.1, .2, .3, .4]), (2, 1)))
    traits = SourceSeedParameters(jnp.array([2., 3.]), jnp.array([4., 5.]),
        tissue.leaf_chemistry, jnp.array([.2, .7]), jnp.array([.01, .02]),
        jnp.zeros(2), jnp.array([.1, .2]), .3)
    mortality = MortalityRates(jnp.full(2, .1), *(jnp.zeros(2) for _ in range(5)), mask)
    options = dict(root_fraction=host.PFT_ROOTS,
        tissue_parameters=tissue, seed_parameters=traits,
        surface_profile=grown.soil_boundary.surface_profile,
        leaf_habit=grown.phenology.habit, cold_status=grown.phenology.state.cold_status,
        drought_status=grown.phenology.state.drought_status,
        fragmentation=FragmentationParameters(jnp.full(4, .1), .1, jnp.array(scalar.size)),
        temperature_scalar=scalar, moisture_scalar=scalar, dispersal=True)
    combined = jax.jit(lambda: advance_population_patch(
        patch, grown.stage, mortality, height, **options))()
    assert combined.valid
    np.testing.assert_allclose(combined.patch.cohorts.number, result.population.number)
    np.testing.assert_allclose(combined.patch.litter.incoming.leaf,
        grown.litter.input.pools.leaf + result.death.litter.pools.leaf)
    from gpu_ctsm.driver.source_demography import advance_source_daily_patch, SourceMortalitySnapshot
    from gpu_ctsm.driver.source_disturbance import initialize_source_cohort_memory
    from gpu_ctsm.demography.recruitment import DefaultRecruitment
    from gpu_ctsm.demography.patch_spawn_cleanup import cleanup_spawn_patch
    from gpu_ctsm.biogeochem.allometry import AllometricValue
    from test_fusion import analytic_geometry

    typed = patch._replace(cohorts=s._replace(memory=s.memory._replace(
        extra=initialize_source_cohort_memory(2))))
    snapshot = SourceMortalitySnapshot(mortality, s.number, s.age, s.plants.diameter,
                                       s.plants.carbon.storage, jnp.array(True))

    def no_recruits(p, bank):
        receipt = DefaultRecruitment(bank, p.cohorts.plants, jnp.zeros(2),
            jnp.zeros(2, bool), None, jnp.zeros(2), jnp.array(True))
        return receipt, height, 1, jnp.ones(2), initialize_source_cohort_memory(2), jnp.zeros(2)

    def cleanup(p):
        from gpu_ctsm.driver.source_disturbance import fuse_source_cohort_memory
        return cleanup_spawn_patch(p, analytic_geometry, lambda _: (host.PFT_ROOTS, tissue),
            pft_capacity=2, nclmax=2, size_tolerance=.01, age_tolerance=.4,
            max_cohorts=2, max_fusion_passes=1, extra_fusion=fuse_source_cohort_memory)

    def daily(snap):
        return advance_source_daily_patch(typed, snap,
            lambda p: AllometricValue(jnp.ones(2), jnp.zeros(2), mask),
            jnp.zeros(3), jnp.zeros(1), lambda p: (grown.stage, height),
            no_recruits, cleanup, population_options=options)

    run_daily = jax.jit(daily)
    updated = run_daily(snapshot)
    assert updated.valid
    np.testing.assert_allclose(updated.disturbance[0], .3 * .1 / 365. * jnp.sum(s.number))
    np.testing.assert_allclose(updated.patch.cohorts.number, combined.patch.cohorts.number)
    stale = run_daily(snapshot._replace(storage=snapshot.storage + 1.))
    assert not stale.valid
    jax.tree.map(np.testing.assert_array_equal, stale.patch, typed)
    from source_environmental_record import advance_tropical_demographic_patch
    from test_environmental_cohort_phenology import setup as phenology_setup
    from gpu_ctsm.driver.phenology import cohort_phenology_from_site
    from gpu_ctsm.biogeochem.growth import growth_targets

    _, prepared, _ = daily_setup()
    _, _, _, phenology_traits, _ = phenology_setup()
    typed = typed._replace(cohorts=typed.cohorts._replace(
        canopy_trim=jnp.broadcast_to(host.ALL.canopy_trim, (2,)),
        leaf_to_root_ratio=jnp.broadcast_to(1. / host.ALL.root_to_leaf, (2,))))

    def controller(plants, day):
        def targets(d, el, er, es, active):
            return growth_targets(d, host.ALL._replace(leaf_elongation=el,
                root_elongation=er, stem_elongation=es), height_mode=3,
                leaf_mode=2, wood_mode=3, active=active)
        return cohort_phenology_from_site(plants, day, host.PFT_IDS, phenology_traits, targets)

    def tropical(use_pft):
        return advance_tropical_demographic_patch(typed, prepared, grown.phenology,
            mortality_parameters=MortalityParameters(.1, 0., .2, 0., .5, 0., -5.,
                                                     0., 9.9e32, 0., 9.9e32),
            btran=jnp.ones(2), population_options=options,
            recruitment_options=dict(min_height=jnp.array([1., 2.]),
                recruit_leaf_to_root=jnp.ones(2), pft_leaf_to_root=jnp.ones(2),
                allometry=host.ALL, crown_parameters=host.CROWN, spread=.5,
                leaf_habit=grown.phenology.habit, cold_status=grown.phenology.state.cold_status,
                elongation=grown.phenology.state.elongation,
                root_drop=jnp.zeros(2), stem_drop=jnp.zeros(2), use_pft=use_pft),
            cohort_controller=controller,
            crown_geometry=lambda p: AllometricValue(jnp.ones(2), jnp.zeros(2), mask),
            cleanup=cleanup, other_disturbance=jnp.zeros(3), landuse_rates=jnp.zeros(1))

    tropical_day = jax.jit(tropical)
    actual = tropical_day(jnp.zeros(2, bool))
    assert actual.valid
    np.testing.assert_allclose(actual.patch.cohorts.number[jnp.argsort(actual.patch.cohorts.pft)], combined.patch.cohorts.number)
    overflow = tropical_day(jnp.ones(2, bool))
    assert not overflow.valid
    jax.tree.map(np.testing.assert_array_equal, overflow.patch, typed)
    failed = advance(1e6)
    assert not failed.valid
    jax.tree.map(np.testing.assert_array_equal, failed.patch, patch)


def test_population_recruitment_preserves_canopy_ancestry_and_rolls_back_late_failure():
    from gpu_ctsm.driver.source_demography import IntegratedPopulationPatch, recruit_population_patch
    from gpu_ctsm.demography.patch_spawn_cleanup import cleanup_spawn_patch
    from test_patch_pair import inputs as patches
    from test_cohort_insertion import case_inputs
    from test_patch_spawn_cleanup import mapping, memory
    from test_fusion import analytic_geometry

    patch, _ = patches()
    cohorts, seeds, recruits, heights, extra = case_inputs(0)
    prior = patch._replace(cohorts=cohorts, area=jnp.array(1.))
    integrated = prior._replace(litter=prior.litter._replace(
        seeds=jax.tree.map(lambda x: x[0], seeds)))
    proposal = IntegratedPopulationPatch(integrated, None, jnp.array(True))

    def prepare(p, bank):
        return recruits, heights, 1, jnp.ones(3), extra, jnp.array([.1, .2, .3])

    def cleanup(p):
        return cleanup_spawn_patch(p, analytic_geometry, mapping, pft_capacity=3,
            nclmax=2, size_tolerance=.01, age_tolerance=.4, max_cohorts=6,
            max_fusion_passes=1, extra_fusion=memory)

    result = jax.jit(lambda p, q: recruit_population_patch(p, q, prepare, cleanup))(prior, proposal)
    assert result.valid and result.insertion.inserted == 3
    old = result.insertion.source_index < cohorts.active.size
    np.testing.assert_array_equal(result.patch.canopy.crown_area[old],
        prior.canopy.crown_area[result.insertion.source_index[old]])
    np.testing.assert_array_equal(result.patch.litter.seeds.germinated, recruits.seeds.germinated[0])

    def fail(p):
        return cleanup(p)._replace(valid=jnp.array(False))

    failed = recruit_population_patch(prior, proposal, prepare, fail)
    assert not failed.valid and failed.insertion.valid
    jax.tree.map(np.testing.assert_array_equal, failed.patch, prior)
