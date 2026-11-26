"""Post-growth source reproduction, natural death and default seed proposal."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.demography import PopulationState,population_valid
from ..demography.mortality import prepare_natural_death,mortality_number_derivative
from ..demography.seeds import (release_reproduction,site_seed_rain,distribute_seed_rain,
    default_seed_bank_step,seed_litter_boundary)
from ..biogeochem.turnover import carbon_total
from ..biogeochem.allometry import allometric_targets
from ..biogeochem.mortality import mortality_rates,mortality_root_temperature


class SourceMortalitySnapshot(NamedTuple):
    rates: object
    number: object
    age: object
    diameter: object
    storage: object
    valid: object


def prepare_source_mortality(plants,population,allometry,parameters,btran,root_fraction,
        soil_temperature,mean_temperature24,leaf_habit,*,height_mode,leaf_mode,
        starvation_model=1,active=True):
    """Capture native mortality from pre-growth plants and explicit host inputs.

    btran is the actual held cohort/PFT stress, not inferred from average
    extraction. mean_temperature24 is the source completed patch mean. Current
    leaf elongation does not change the fully flushed starvation denominator.
    """
    if plants.phenology is None:raise ValueError('explicit established cohort phenology required')
    if population.number.shape!=plants.diameter.shape:raise ValueError('matching cohort population required')
    target=allometric_targets(plants.diameter,allometry.height,allometry.leaf,
        allometry.canopy_trim,allometry.crown_reduction,1.,1.,allometry.root_to_leaf,
        allometry.storage_cushion,height_mode=height_mode,leaf_mode=leaf_mode,active=active)
    thermal=mortality_root_temperature(root_fraction,soil_temperature)
    rates=mortality_rates(plants.carbon.storage,target.flushed_leaf,plants.diameter,population.age,
        btran,thermal,mean_temperature24,leaf_habit,plants.phenology.status,parameters,
        starvation_model=starvation_model,active=active)
    valid=population_valid(population)&jnp.all(target.valid)&jnp.all(rates.valid)
    return SourceMortalitySnapshot(rates,population.number,population.age,plants.diameter,plants.carbon.storage,valid)


class SourceSeedParameters(NamedTuple):
    decay_rate: object  # PFT year-1
    germination_rate: object
    leaf_chemistry: object  # PFT,chemical class
    storage_reproduction_fraction: object  # cohort
    supplement: object  # PFT kgC/m2/year
    external_import: object  # PFT kgC/site/day
    dispersal_fraction: object  # PFT
    disturbance_fraction: object  # source mortality split, scalar


class SourcePopulationProposal(NamedTuple):
    population: PopulationState
    plants: object  # post-release pools; allocation receipt remains in stage
    release: object
    death: object
    rain: object
    distribution: object
    bank: object
    soil_decay: object
    carbon_residual: object  # kgC/patch m2, excludes growth already in stage
    disturbance_resolved: object  # recruitment is still a separate required stage
    valid: object


def prepare_source_population(initial,stage,mortality,*,cohort_pft,canopy_layer,patch_area,root_fraction,
        tissue_parameters,seed_parameters,surface_profile,leaf_habit,cold_status,drought_status,
        years_per_day=1./365.,track_age=True,dispersal=False,active=True):
    """One complete mapped patch, source pre-disturbance population boundary.

    mortality may be a SourceMortalitySnapshot from prepare_source_mortality;
    it MUST be computed from pre-growth cohorts. The function never recomputes starvation
    from post-growth storage. stage supplies post-turnover/growth plants and
    the original net-allocation receipt. Rain, mortality litter and seed pools
    use old counts; counts decline after these fluxes. Cohort age advances
    after mortality, matching EDMain. Recruitment consumes germinated stocks.
    death.disturbance_number is a pre-integration demand indicator, not the
    exact count removed by later spawning: native spawning applies carried
    mortality rates to post-integration/recruitment/fusion cohort counts.
    """
    from ..biogeochem.fates_npp_boundary import net_allocation_from_carbon_stage
    sp=seed_parameters;old=initial;plants=stage.state
    snapshot_valid=True
    if isinstance(mortality,SourceMortalitySnapshot):
        snapshot_valid=(mortality.valid&jnp.array_equal(mortality.number,old.number)
            &jnp.array_equal(mortality.age,old.age))
        mortality=mortality.rates
    if old.number.shape!=plants.diameter.shape or jnp.shape(cohort_pft)!=old.number.shape:
        raise ValueError('preserve explicit established cohort population/PFT capacities')
    if not jnp.issubdtype(jnp.asarray(cohort_pft).dtype,jnp.integer):raise ValueError('integer cohort PFT mapping required')
    if old.seeds.viable.shape[0]!=1:raise ValueError('one explicitly mapped complete patch required')
    n=old.seeds.viable.shape[1]
    for value in (sp.decay_rate,sp.germination_rate,sp.supplement,sp.external_import,sp.dispersal_fraction):
        if jnp.shape(value)!=(n,):raise ValueError('explicit complete PFT seed parameters required')
    if jnp.shape(leaf_habit)!=(n,) or jnp.shape(drought_status)!=(n,):
        raise ValueError('explicit complete PFT phenology mapping required')
    net=net_allocation_from_carbon_stage(stage)
    release=release_reproduction(plants.carbon,net.value.reproduction,active=active)
    released=plants._replace(carbon=release.pools)
    derivative=mortality_number_derivative(mortality,old.number,canopy_layer,
        tissue_parameters.woody,sp.disturbance_fraction,years_per_day,active=active)
    death=prepare_natural_death(released,old.number,mortality,canopy_layer,patch_area,
        root_fraction,tissue_parameters,sp.storage_reproduction_fraction,sp.disturbance_fraction,
        years_per_day,active=active)
    rain=site_seed_rain(release.released,plants.carbon.storage,old.number,derivative.derivative,
        sp.storage_reproduction_fraction,cohort_pft,n,years_per_day=years_per_day,active=active)
    distribution=distribute_seed_rain(rain,patch_area,jnp.atleast_1d(patch_area),jnp.ones(n,bool),
        sp.supplement,sp.external_import,sp.dispersal_fraction,dispersal=dispersal,years_per_day=years_per_day)
    bank=default_seed_bank_step(old.seeds,distribution.local,distribution.external,sp.decay_rate,
        sp.germination_rate,leaf_habit,cold_status,drought_status,years_per_day=years_per_day)
    soil=seed_litter_boundary(bank,jnp.ones(1),sp.leaf_chemistry,surface_profile)
    age=old.age+jnp.where(jnp.asarray(active,bool)&track_age,years_per_day,0.)
    candidate=PopulationState(death.number,age,bank.state)
    safe_area=jnp.where(patch_area>0.,patch_area,1.)
    before=jnp.sum(jnp.where(active,carbon_total(plants.carbon)*old.number,0.))/safe_area
    after=jnp.sum(jnp.where(active,carbon_total(released.carbon)*candidate.number,0.))/safe_area
    residual=(after-before+jnp.sum(bank.state.viable+bank.state.germinated-old.seeds.viable-old.seeds.germinated)
        +death.litter.source+jnp.sum(soil.daily_mass)
        +(jnp.sum(distribution.exported)-distribution.external_total)/safe_area)
    storage_receipt=jnp.sum(rain.dying_storage)/safe_area-jnp.sum(death.seed_carbon)
    valid=(snapshot_valid&population_valid(old)&jnp.all(stage.valid)&jnp.all(mortality.valid)&jnp.all(net.valid)
        &release.valid&death.valid&rain.valid&distribution.valid&bank.valid&soil.valid&population_valid(candidate)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10)&(jnp.abs(storage_receipt)<1e-12))
    selected=jax.tree.map(lambda new,prior:jnp.where(valid,new,prior),candidate,old)
    selected_plants=jax.tree.map(lambda new,prior:jnp.where(valid,new,prior),released,plants)
    resolved=valid&jnp.all(death.disturbance_number==0.)
    return SourcePopulationProposal(selected,selected_plants,release,death,rain,distribution,bank,soil,residual,resolved,valid)


class IntegratedPopulationPatch(NamedTuple):
    patch: object
    litter: object
    valid: object


def integrate_population_patch(initial, population, living_litter, height, respiration_hold,
                               net_allocation, fragmentation, temperature_scalar, moisture_scalar,
                               *, pft_capacity):
    """Commit the pre-recruitment population and complete litter receipts together.

    The caller provides the accepted growth diagnostics in the original cohort
    order. Existing litter fragments before today's living and death inputs
    enter storage. Seed decay still goes directly to the soil export boundary.
    Recruitment and patch spawning consume this result separately.
    """
    from ..demography.patch_fusion import patch_state_valid
    from ..biogeochem.litter import LitterInput, fragment_litter

    cohorts = initial.cohorts
    if jnp.shape(height) != cohorts.number.shape:
        raise ValueError('updated heights must preserve the cohort axis')
    additions = population.death.litter
    incoming = LitterInput(
        jax.tree.map(jnp.add, living_litter.pools, additions.pools),
        living_litter.source + additions.source,
        living_litter.residual + additions.residual,
        living_litter.valid & additions.valid,
    )
    litter = fragment_litter(initial.litter.pools, incoming, fragmentation,
                             temperature_scalar, moisture_scalar)
    bank = population.bank
    stocks = jax.tree.map(lambda x: x[0], population.population.seeds)
    patch_litter = initial.litter._replace(
        pools=litter.state, incoming=incoming.pools, fragmented=litter.fragmented,
        seeds=stocks, seed_local=population.distribution.local[0],
        seed_external=population.distribution.external[0],
        seed_decay=initial.litter.seed_decay._replace(
            viable=bank.viable_decay[0], germinated=bank.germinated_decay[0]),
        germination=bank.germination[0],
    )
    updated = cohorts._replace(
        plants=population.plants, number=population.population.number,
        age=population.population.age, height=height,
        isnew=jnp.zeros_like(cohorts.isnew),
        memory=cohorts.memory._replace(respiration=respiration_hold,
                                      net_allocation=net_allocation),
    )
    proposal = initial._replace(cohorts=updated, litter=patch_litter)
    # Growth can cross cohort heights. The native recruitment boundary sorts
    # after insertion, so validate the payload here without reordering it.
    from ..demography.cohorts import cohort_inventory_valid
    from ..demography.patch_litter import patch_litter_valid
    valid = (population.valid & litter.valid & patch_state_valid(initial, pft_capacity)
             & cohort_inventory_valid(updated, pft_capacity, require_order=False,
                                      allow_zero_number=True, allow_depleted=True)
             & patch_litter_valid(patch_litter))
    selected = jax.tree.map(lambda new, old: jnp.where(valid, new, old), proposal, initial)
    return IntegratedPopulationPatch(selected, litter, valid)


class RecruitedPopulationPatch(NamedTuple):
    patch: object
    insertion: object
    cleanup: object
    valid: object


def recruit_population_patch(initial, integrated, prepare_recruits, cleanup):
    """Apply recruitment and cleanup inside the population transaction.

    prepare_recruits(patch, seeds) returns the native recruitment proposal,
    height, layer, PFT leaf-to-root trait, recruit host memory and absolute
    crown areas in PFT order. cleanup
    runs native level-one termination, fusion and level-two termination.
    """
    from ..demography.cohorts import insert_recruits
    from ..demography.canopy import CanopyMemory

    patch = integrated.patch
    seeds = jax.tree.map(lambda x: x[None, :], patch.litter.seeds)
    recruits, height, layer, leaf_to_root, extra, recruit_area = prepare_recruits(patch, seeds)
    if jnp.shape(recruit_area) != recruits.number.shape:
        raise ValueError('one absolute crown area per recruit candidate required')
    inserted = insert_recruits(patch.cohorts, seeds, recruits, height, layer,
                               leaf_to_root, patch.area, extra=extra)
    source = inserted.source_index
    capacity = patch.cohorts.active.size
    old = (source >= 0) & (source < capacity)
    slot = jnp.clip(source, 0, capacity - 1)
    recruit_slot = jnp.clip(source - capacity, 0, recruits.number.size - 1)
    crown = jnp.where(old, patch.canopy.crown_area[slot], recruit_area[recruit_slot])
    canopy = CanopyMemory(
        jnp.where(source >= 0, crown, 0.),
        jnp.where(old, patch.canopy.yesterday_layer[slot],
                  jnp.where(inserted.inventory.active, inserted.inventory.canopy_layer, 0.)),
    )
    proposal = patch._replace(cohorts=inserted.inventory, canopy=canopy,
        litter=patch.litter._replace(seeds=jax.tree.map(lambda x: x[0], inserted.seeds)))
    cleaned = cleanup(proposal)
    valid = integrated.valid & inserted.valid & cleaned.valid
    selected = jax.tree.map(lambda new, prior: jnp.where(valid, new, prior),
                            cleaned.patch, initial)
    return RecruitedPopulationPatch(selected, inserted, cleaned, valid)


def advance_population_patch(initial, stage, mortality, height, *,
        root_fraction, tissue_parameters, seed_parameters, surface_profile,
        leaf_habit, cold_status, drought_status, fragmentation, temperature_scalar,
        moisture_scalar, days_per_year=365., track_age=True, dispersal=False):
    """Integrate one patch's actual daily growth, mortality and litter receipts.

    The input patch carries pre-growth counts and the mortality snapshot.
    Height and stage describe current growth in the same cohort order.
    """
    from ..biogeochem.fates_gas_boundary import prepare_respiration_hold
    from ..biogeochem.fates_npp_boundary import net_allocation_from_carbon_stage
    from ..biogeochem.litter import tissue_litter_input

    cohorts = initial.cohorts
    active = cohorts.active
    seeds = jax.tree.map(lambda x: x[None, :], initial.litter.seeds)
    population = prepare_source_population(
        PopulationState(cohorts.number, cohorts.age, seeds), stage, mortality,
        cohort_pft=cohorts.pft, canopy_layer=cohorts.canopy_layer,
        patch_area=initial.area, root_fraction=root_fraction,
        tissue_parameters=tissue_parameters, seed_parameters=seed_parameters,
        surface_profile=surface_profile, leaf_habit=leaf_habit, cold_status=cold_status,
        drought_status=drought_status, years_per_day=1. / days_per_year,
        track_age=track_age, dispersal=dispersal, active=active)
    hold = prepare_respiration_hold(
        cohorts.memory.respiration, stage.budget, days_per_year, active=active)
    net = net_allocation_from_carbon_stage(stage)
    density = cohorts.number / jnp.where(initial.area > 0., initial.area, 1.)
    returned = 0. if stage.herbivory is None else stage.herbivory.litter
    living = tissue_litter_input(
        stage.total_litter, density, stage.state.diameter, root_fraction,
        tissue_parameters, herbivory_return=returned, active=active)
    population = population._replace(valid=population.valid & hold.valid
        & jnp.all(net.valid) & jnp.all(jnp.where(active, stage.pending_carbon == 0., True)))
    return integrate_population_patch(
        initial, population, living, height, hold.state, net.value,
        fragmentation, temperature_scalar, moisture_scalar,
        pft_capacity=seeds.viable.shape[-1])


def advance_source_daily_patch(initial, mortality, crown_geometry, other_disturbance,
        landuse_rates, grow, prepare_recruits, cleanup, *, population_options, nocomp=False):
    """Capture disturbance, grow, integrate counts and recruit in source order.

    grow receives the patch with its pre-growth mortality and freshly measured
    crown cache. It returns a daily carbon stage and updated heights. The
    returned rates remain tied to the donor patch and use pre-growth geometry.
    """
    from .source_disturbance import prepare_source_patch_disturbance
    from .source_patch_dynamics import DailyPatchProposal

    tissue = population_options['tissue_parameters']
    seed = population_options['seed_parameters']
    captured = prepare_source_patch_disturbance(
        initial, mortality, crown_geometry, tissue.woody, seed.disturbance_fraction,
        other_disturbance, landuse_rates, pft_capacity=initial.litter.seeds.viable.size,
        years_per_day=1. / population_options.get('days_per_year', 365.), nocomp=nocomp)
    stage, height = grow(captured.patch)
    integrated = advance_population_patch(
        captured.patch, stage, mortality, height, **population_options)
    integrated = integrated._replace(valid=integrated.valid & captured.valid)
    final = recruit_population_patch(initial, integrated, prepare_recruits, cleanup)
    return DailyPatchProposal(
        final.patch, jnp.where(final.valid, captured.rates.rates, 0.),
        jnp.where(final.valid, captured.rates.landuse, 0.), final.valid)


def prepare_default_patch_recruits(patch, seeds, min_height, recruit_leaf_to_root,
        pft_leaf_to_root, allometry, crown_parameters, spread, leaf_habit,
        cold_status, elongation, root_drop, stem_drop, *, height_mode, leaf_mode,
        wood_mode, sapwood_mode=1, root_mode=1, storage_mode=1, use_pft=True,
        recruit_host_memory=None):
    """Build native default recruits for the daily patch insertion boundary."""
    from ..biogeochem.allometry import height_allometry
    from ..biogeophys.vegetation_geometry import crown_area
    from ..demography.recruitment import default_recruitment
    from .source_disturbance import SourceCohortMemory, initialize_source_cohort_memory

    cohorts = patch.cohorts
    recruits = default_recruitment(
        seeds, patch.area, min_height, recruit_leaf_to_root, allometry,
        leaf_habit, cold_status, elongation, root_drop, stem_drop,
        leaf_age_capacity=cohorts.plants.carbon.leaf.shape[-1],
        height_mode=height_mode, leaf_mode=leaf_mode, wood_mode=wood_mode,
        sapwood_mode=sapwood_mode, root_mode=root_mode, storage_mode=storage_mode,
        use_pft=use_pft)
    diameter = recruits.plants.diameter
    height = height_allometry(diameter, allometry.height, mode=height_mode,
                              active=recruits.active)
    crown = crown_area(diameter, height, allometry.leaf, crown_parameters, spread,
                      0., leaf_mode=leaf_mode, active=recruits.active)
    valid = recruits.valid & jnp.all(jnp.where(recruits.active, height.valid & crown.valid, True))
    extra = recruit_host_memory
    prior = cohorts.memory.extra
    if isinstance(prior, SourceCohortMemory):
        extra = initialize_source_cohort_memory(
            recruits.number.size, host=recruit_host_memory, dtype=cohorts.number.dtype)
    return (recruits._replace(valid=valid), height.value, 1, pft_leaf_to_root,
            extra, crown.value * recruits.number)
