"""Source-phase example binding real physics, daily vegetation and soil/gas.

One fixed unit-area patch with the vegetated_land synthetic parameterization.
The caller supplies soil/gas state, explicit nitrogen/mineral inputs, source
drainage parameters and the calendar. This is not the historical site setup.
"""
import jax
import jax.numpy as jnp
import vegetated_land as host
from gpu_ctsm.biogeochem.growth import growth_targets
from gpu_ctsm.biogeophys.root_profiles import map_pft
from gpu_ctsm.driver.phenology import cohort_phenology_from_site
from gpu_ctsm.driver.source_daily_vegetation import prepare_source_daily_vegetation
from gpu_ctsm.driver.source_record_runner import advance_source_record,FatesRootGeometry,demographic_root_geometry
from gpu_ctsm.biogeophys.vegetation_geometry import cohort_geometry


def make_cheng_replay_step(*, column, drainage, perched, roots, aboveground, woody,
                           site_area, canopy_config, daily, soil_methane, next_ground,
                           history, max_attempts=32, return_interval_trace=False,
                           canopy_temperature_bounds=None, topmodel_parameters=None, groundwater_parameters=None,
                           phase_change_model="clapp_hornberger"):
    """Bind configured Panama inputs to separately compiled record stages."""
    from gpu_ctsm.driver.replay import advance_replay_record

    @jax.jit
    def physics(site, payload, record_seconds):
        strata = site.clock.geometry.nrad.shape[-2]
        spread = site.patch_topology.spread
        if site.clock.geometry.nrad.ndim == 3:
            return host.integrate_patches(site.land, site.demography, payload.forcing,
                site.clock, site_area=site_area, spread=spread, pft_profiles=roots,
                canopy_config=canopy_config, column=column, max_attempts=max_attempts,
                record_seconds=record_seconds,
                non_aquifer_parameters=drainage, perched_parameters=perched,
                canopy_temperature_bounds=canopy_temperature_bounds,
                differentiate=False, topmodel_parameters=topmodel_parameters,
                groundwater_parameters=groundwater_parameters, phase_change_model=phase_change_model)
        patch = jax.tree.map(lambda x: x[0], site.demography)
        return host.integrate(site.land, patch.cohorts.plants, payload.forcing,
            pft_profiles=roots, radiation_clock=site.clock, max_attempts=max_attempts,
            phase_change_model=phase_change_model, non_aquifer_parameters=drainage,
            perched_parameters=perched, record_journals=True, patch=patch,
            strata=strata, spread=spread, column=column, canopy=canopy_config(patch),
            record_seconds=record_seconds,
            differentiate=False, topmodel_parameters=topmodel_parameters,
            groundwater_parameters=groundwater_parameters)

    @jax.jit
    def accept(state, record, interval):
        payload = record.payload

        def finish(old, physical, candidate):
            strata = old.clock.geometry.nrad.shape[-2]
            doalb = payload.doalb
            if old.clock.geometry.nrad.ndim == 3:
                before, after = old.demography, candidate.demography
                doalb |= jnp.any((before.active != after.active) |
                    (after.active & (before.identifier != after.identifier)))
                options = dict(patches=after, canopy_config=canopy_config)
            else:
                patch = jax.tree.map(lambda x: x[0], candidate.demography)
                canopy = canopy_config(patch)
                options = dict(patch=patch, canopy=canopy, next_optics=canopy.optics)
            return host.finish_clocked_record(physical, old.land, candidate.plants,
                payload.forcing, payload.next_forcing, old.clock, doalb,
                strata=strata, spread=candidate.patch_topology.spread,
                column=column, next_ground=next_ground, **options)

        root_profiles = roots[..., :column.hydrologic_layers]
        def advance(model, _):
            return advance_source_record(model, payload.time_of_day,
                lambda _: interval, lambda site, window: daily(site, window, payload),
                finish, lambda old, candidate, prepared, interval: soil_methane(candidate, payload),
                lambda site: demographic_root_geometry(
                    site.demography, site_area, aboveground, root_profiles),
                column.grid, column.hydraulics, supplemental_nitrogen=True,
                demographic_root_traits=(root_profiles, woody), early_soil=True)

        out = advance_replay_record(state, record, advance,
            lambda step: history(state.model.site, step))
        step = out.source
        gates = jnp.stack((interval.valid, step.environment.valid, step.dynamics_valid,
            step.record.committed, step.biogeochemistry.committed, step.committed,
            True if out.monthly is None else out.monthly.valid))
        budgets = jnp.stack((step.record.interval.water_residual, step.record.interval.energy_residual,
            step.biogeochemistry.carbon_residual, step.biogeochemistry.nitrogen_residual))
        return out.checkpoint, out.committed, gates, budgets

    def step(state, record):
        interval = physics(state.model.site, record.payload, state.model.carbon_phase.timestep)
        result = accept(state, record, interval)
        return (*result, interval.trace) if return_interval_trace else result

    return step


def advance_environmental_source_record(initial,record,next_record,doalb,time_of_day,
        day_of_year,parameters,bgc_inputs,litter_parameters,*,source_snow,
        non_aquifer_parameters,perched_parameters,vcmax=50.,max_attempts=128,
        validity_policy='strict',supplemental_nitrogen=True,transport_spinup_multiplier=1.,
        demographic_producers=None,daily_demography=None,
        physical_column=host.EXAMPLE_COLUMN,pft_profiles=host.PFT_ROOTS,
        pft_aboveground=None,pft_woody=None,canopy_config=None,next_ground=None,
        differentiate=True):
    """Actual selected producers with one source-phase record checkpoint.

    bgc_inputs(old_site,daily_site,prepared,packet) provides explicit held
    nitrogen litter/mineral/static fields; physical fields and carbon litter,
    root respiration and patch NPP are replaced by the authoritative producers.
    Demographic checkpoints require a patch-aware daily dynamics callback.
    A one-element tuple supplies dynamics and selects built-in physics and optics.
    A two-element tuple supplies patch-aware physics and dynamics and uses
    the built-in optics. A patch mosaic needs a batched radiation clock.
    A third callback overrides built-in optics. The built-in finalizer
    reads the daily candidate and uses the stratum capacity of the clock.

    daily_demography names the example's configured tropical daily binding.
    It receives a callable phenology(site,prepared) that produces the
    site-day phenology, plus patch_options and the restructure and
    litter/canopy configuration accepted by advance_tropical_demographic_day:
    site_area, create_patch, transfer, cleanup, cohort_fusion, canopy_update,
    litter_boundary and structure_options. It supplies the dynamics callback
    only. The built-in physics and optics use the initialized clock's patch
    capacity. Supply demographic_producers to override the default physics.
    The selected physical column and PFT parameters feed physics, optics,
    and the soil/gas boundary. canopy_config maps the current patch to its
    canopy traits, including after daily topology changes.
    """
    if pft_aboveground is None:
        pft_aboveground=jnp.broadcast_to(host.ALL.woody.aboveground_fraction,
            (pft_profiles.shape[0],))
    if pft_woody is None:
        pft_woody=jnp.ones(pft_profiles.shape[0],bool)

    def canopy_options(patch):
        if canopy_config is None:
            return {}
        return dict(canopy=canopy_config(patch))

    def physics(site):
        options = {}
        if site.demography is not None:
            if site.clock.geometry.nrad.ndim == 3:
                if source_snow is not None:
                    raise ValueError('patch mosaic physics is snow-free')
                return host.integrate_patches(site.land,site.demography,record,site.clock,
                    site_area=1. if daily_demography is None else daily_demography.site_area,
                    spread=site.patch_topology.spread,vcmax=vcmax,pft_profiles=pft_profiles,
                    canopy_config=canopy_config,column=physical_column,
                    record_seconds=initial.carbon_phase.timestep,max_attempts=max_attempts,
                    validity_policy=validity_policy,non_aquifer_parameters=non_aquifer_parameters,
                    perched_parameters=perched_parameters,differentiate=differentiate)
            options = dict(patch=jax.tree.map(lambda x: x[0], site.demography),
                spread=site.patch_topology.spread, strata=site.clock.geometry.nrad.shape[0])
        return host.integrate(site.land,site.plants,record,vcmax,pft_profiles,
            host.PFT_IDS,radiation_clock=site.clock,max_attempts=max_attempts,
            validity_policy=validity_policy,phase_change_model='clapp_hornberger',
            source_snow=source_snow,record_seconds=initial.carbon_phase.timestep,
            non_aquifer_parameters=non_aquifer_parameters,perched_parameters=perched_parameters,
            record_journals=True,column=physical_column,differentiate=differentiate,
            **canopy_options(options.get("patch")),**options)

    def dynamics(site,prepared):
        traits=host.CanopyTraits(vcmax,83.5,1e6,1.5,.00963,2.43,2.525e-6,host.RATES)
        env=host.LeafEnvironment(record.temperature,record.specific_humidity,record.pressure,
            record.co2_partial_pressure,record.oxygen_partial_pressure,100.,.8,record.coszen,
            record.direct_shortwave,record.diffuse_shortwave)
        geometry=host.prepare_vegetation_radiation(site.plants,host.DENSITY,host.ALL,
            host.CROWN,host.AREA,.5,host.WIDTHS,host.OPTICS,traits,env,height_mode=3,
            leaf_mode=2,cohort_pft=host.PFT_IDS,snow_depth=prepared.interval.state.cover.depth,
            radiation_clock=site.clock,validity_policy=validity_policy)
        def controller(plants,day):
            def targets(d,el,er,es,active):
                return growth_targets(d,host.ALL._replace(leaf_elongation=el,root_elongation=er,
                    stem_elongation=es),height_mode=3,leaf_mode=2,wood_mode=3,active=active)
            return cohort_phenology_from_site(plants,day,host.PFT_IDS,parameters.cohort,targets)
        daily=prepare_source_daily_vegetation(site,prepared,latitude=parameters.latitude,
            day_of_year=day_of_year,site_parameters=parameters.site,
            patch_canopy_area=jnp.atleast_1d(geometry.vegetated_fraction),grid=host.GRID,
            hydraulics=host.HYDRAULICS,pft_root_fraction=host.PFT_ROOTS,
            max_rooting_index=parameters.max_rooting_index,cohort_pft=host.PFT_IDS,
            cohort_controller=controller,targets=host.prepare(site.plants).targets,
            turnover_parameters=host.TURNOVER,cohort_number=host.DENSITY,patch_area=1.,
            isnew=jnp.zeros_like(host.PFT_IDS,dtype=bool),litter_parameters=litter_parameters,
            phase_two=True,prepare_allocation=host.prepare,growth_allocation=host.grow,
            cohort_crown_area=lambda plants:cohort_geometry(plants,host.ALL,host.CROWN,host.AREA,
                .5,vcmax,jnp.sum(host.WIDTHS),height_mode=3,leaf_mode=2).crown_area*host.DENSITY)
        traits_valid=(jnp.all(litter_parameters.tissue.woody)&jnp.all(jnp.abs(
            litter_parameters.tissue.aboveground_fraction-host.ALL.woody.aboveground_fraction)<1e-12))
        return daily.candidate._replace(valid=daily.valid&geometry.valid&traits_valid)

    def optics(old,interval,daily):
        options = {}
        if daily.demography is not None:
            nrad = old.clock.geometry.nrad
            if nrad.ndim == 3:
                changed = jnp.any((old.demography.active != daily.demography.active) |
                    (daily.demography.active & (old.demography.identifier != daily.demography.identifier)))
                return host.finish_clocked_record(interval,old.land,daily.plants,record,
                    next_record,old.clock,doalb | changed,vcmax,validity_policy=validity_policy,
                    source_snow=source_snow,column=physical_column,next_ground=next_ground,
                    patches=daily.demography,canopy_config=canopy_config,
                    spread=daily.patch_topology.spread,strata=nrad.shape[-2])
            options = dict(
                patch=jax.tree.map(lambda x: x[0], daily.demography),
                spread=daily.patch_topology.spread,
                strata=nrad.shape[-2])
        optics_options=canopy_options(options.get("patch"))
        if optics_options:
            optics_options["next_optics"]=optics_options["canopy"].optics
        return host.finish_clocked_record(interval,old.land,daily.plants,record,next_record,
            old.clock,doalb,vcmax,validity_policy=validity_policy,source_snow=source_snow,
            column=physical_column,next_ground=next_ground,**optics_options,**options)

    def roots(site):
        if site.demography is not None:
            return demographic_root_geometry(site.demography,
                1. if daily_demography is None else daily_demography.site_area,
                pft_aboveground,pft_profiles)
        profiles=map_pft(host.PFT_ROOTS,host.PFT_IDS,trailing_axes=1)
        return FatesRootGeometry(host.DENSITY,1.,host.ALL.woody.aboveground_fraction,
            profiles.values,jnp.zeros_like(host.PFT_IDS,dtype=bool))

    root_traits = None
    if daily_demography is not None:
        if demographic_producers is not None:
            raise ValueError('supply daily_demography or demographic_producers, not both')
        if initial.site.demography is None:
            raise ValueError('daily demography configuration requires a demographic checkpoint')

        def dynamics(site,prepared,config=daily_demography):
            day = config.phenology(site,prepared)
            return advance_tropical_demographic_day(site,prepared,day,config.patch_options,
                site_area=config.site_area,create_patch=config.create_patch,
                transfer=config.transfer,cleanup=config.cleanup,
                cohort_fusion=config.cohort_fusion,canopy_update=config.canopy_update,
                litter_boundary=config.litter_boundary,
                structure_options=config.structure_options)

        capacity = initial.site.demography.active.size
        nrad = initial.site.clock.geometry.nrad
        if capacity != 1 and (nrad.ndim != 3 or nrad.shape[0] != capacity):
            raise ValueError('a patch mosaic requires a matching radiation clock')
        topology = initial.site.patch_topology
        if topology is None or topology.spread is None:
            raise ValueError('initialize site spread for demographic optics')
        root_traits = (pft_profiles, pft_woody)
    elif initial.site.demography is not None:
        if demographic_producers is None:
            raise ValueError('demographic replay requires patch-aware physics and dynamics')
        if len(demographic_producers) in (1, 2):
            capacity = initial.site.demography.active.size
            if capacity != 1:
                nrad = initial.site.clock.geometry.nrad
                if nrad.ndim != 3 or nrad.shape[0] != capacity:
                    raise ValueError('a patch mosaic requires a matching radiation clock')
            topology = initial.site.patch_topology
            if topology is None or topology.spread is None:
                raise ValueError('initialize site spread for demographic optics')
            if len(demographic_producers) == 1:
                (dynamics,) = demographic_producers
            else:
                physics, dynamics = demographic_producers
        else:
            physics, dynamics, optics = demographic_producers
        # The example PFT table contains only woody types.
        root_traits = (pft_profiles, pft_woody)
    return advance_source_record(initial,time_of_day,physics,dynamics,optics,bgc_inputs,roots,
        physical_column.grid,physical_column.hydraulics,supplemental_nitrogen=supplemental_nitrogen,
        transport_spinup_multiplier=transport_spinup_multiplier,
        demographic_root_traits=root_traits)


def advance_tropical_demographic_patch(patch, prepared, day, *,
        mortality_parameters, btran, population_options, recruitment_options,
        cohort_controller, crown_geometry, cleanup, other_disturbance, landuse_rates,
        allometry=host.ALL, reproduction=host.REPRO, turnover=host.TURNOVER,
        height_mode=3, leaf_mode=2, wood_mode=3, sapwood_mode=1,
        root_mode=1, storage_mode=1):
    """Daily producer for the example's woody, carbon-only tropical cohorts.

    Trait arrays and seed options are supplied for the current patch. The
    coordinator passes this patch's accepted carbon window in prepared.
    """
    from gpu_ctsm.demography.seeds import DefaultSeedBank
    from gpu_ctsm.driver.source_daily_vegetation import grow_demographic_patch
    from gpu_ctsm.driver.source_demography import (
        advance_source_daily_patch, prepare_default_patch_recruits,
        prepare_source_mortality)
    from gpu_ctsm.state.demography import PopulationState

    cohorts = patch.cohorts
    seeds = DefaultSeedBank(*(x[None, :] for x in patch.litter.seeds))
    population = PopulationState(cohorts.number, cohorts.age, seeds)
    habit = map_pft(day.habit, cohorts.pft, active=cohorts.active)
    traits = allometry._replace(canopy_trim=cohorts.canopy_trim,
        root_to_leaf=1. / jnp.where(cohorts.active & (cohorts.leaf_to_root_ratio > 0.),
                                   cohorts.leaf_to_root_ratio, 1.))
    root_fraction = population_options['root_fraction']
    soil_temperature = prepared.interval.state.land.soil.temperature
    if root_fraction.shape[-1] > soil_temperature.shape[-1]:
        raise ValueError('mortality root profile exceeds the physical soil column')
    modes = dict(height_mode=height_mode, leaf_mode=leaf_mode, wood_mode=wood_mode,
        sapwood_mode=sapwood_mode, root_mode=root_mode, storage_mode=storage_mode)
    mortality = prepare_source_mortality(
        cohorts.plants, population, traits, mortality_parameters, btran,
        root_fraction, soil_temperature[..., :root_fraction.shape[-1]],
        (patch.extra['histories'].temperature.mean
         if isinstance(patch.extra, dict) and 'histories' in patch.extra
         else jnp.squeeze(prepared.daily_temperature)), habit.values, height_mode=height_mode,
        leaf_mode=leaf_mode, active=cohorts.active)
    mortality = mortality._replace(valid=mortality.valid & jnp.all(habit.valid))

    def grow(captured):
        return grow_demographic_patch(captured, prepared.carbon, day, traits,
            reproduction, turnover, cohort_controller, woody=True,
            **modes)

    def recruit(grown, bank):
        return prepare_default_patch_recruits(grown, bank,
            **(modes | recruitment_options))

    return advance_source_daily_patch(patch, mortality, crown_geometry,
        other_disturbance, landuse_rates, grow, recruit, cleanup,
        population_options=population_options)


def advance_tropical_demographic_day(site, prepared, day, patch_options, *,
        site_area, create_patch, transfer, cleanup, cohort_fusion, canopy_update,
        litter_boundary, structure_options):
    """Compose the example's configured tropical producers at the daily gate.

    patch_options(slot, patch, prepared, day) maps the configured traits and
    forcing to the current cohorts and supplies the patch producer's keywords.
    litter_boundary supplies the soil/decomposition grid and litter chemistry.
    """
    from gpu_ctsm.driver.source_patch_dynamics import (
        advance_source_demographic_day, source_treefall_patch_dynamics)
    from gpu_ctsm.driver.soil_bgc_flux import demographic_soil_litter_boundary

    def advance(slot, patch, window, phenology):
        options = patch_options(slot, patch, window, phenology)
        return advance_tropical_demographic_patch(
            patch, window, phenology, cleanup=cleanup, **options)

    def restructure(inventory, rates, landuse, topology):
        return source_treefall_patch_dynamics(
            inventory, rates, landuse, create_patch, transfer, cleanup, cohort_fusion,
            site_area=site_area, next_identifier=topology.next_identifier,
            landuse_allowed=topology.landuse_allowed, **structure_options)

    def export(patches):
        return demographic_soil_litter_boundary(patches, site_area, **litter_boundary)

    return advance_source_demographic_day(
        site, prepared, day, advance, restructure, export, canopy_update)


def cheng_daily_patch_options(patch, day, fates, pft_roots, phenology, *,
        spread, surface_profile, fragmentation, temperature_scalar, moisture_scalar,
        external_seed_import, dispersal_fraction, disturbance_fraction,
        other_disturbance, landuse_rates, dispersal=False):
    """Bind pinned Panama traits and accepted patch histories to the daily producer."""
    from gpu_ctsm.biogeochem.allometry import height_allometry
    from gpu_ctsm.biogeophys.vegetation_geometry import crown_area
    from gpu_ctsm.driver.cheng_fates_traits import map_fates_cold_traits, map_fates_seed_litter

    cohorts = patch.cohorts
    traits = map_fates_cold_traits(fates, cohorts)
    modes = fates.modes
    roots = map_pft(pft_roots, cohorts.pft, trailing_axes=1, active=cohorts.active)
    patch_stress = patch.extra["histories"].water_stress.mean
    stress = map_pft(patch_stress, cohorts.pft, active=cohorts.active)
    seeds, tissue = map_fates_seed_litter(fates, cohorts, woody=phenology.woody,
        external_import=external_seed_import, dispersal_fraction=dispersal_fraction,
        disturbance_fraction=disturbance_fraction)

    def controller(plants, candidate_day):
        ratio = jnp.where(cohorts.active, cohorts.leaf_to_root_ratio, 1.)
        allometry = traits.allometry._replace(canopy_trim=cohorts.canopy_trim,
            root_to_leaf=1. / ratio)

        def targets(diameter, leaf, root, stem, active):
            return growth_targets(diameter, allometry._replace(leaf_elongation=leaf,
                root_elongation=root, stem_elongation=stem), active=active, **modes)

        return cohort_phenology_from_site(plants, candidate_day, cohorts.pft,
            phenology, targets, active=cohorts.active)

    def geometry(inventory):
        state = map_fates_cold_traits(fates, inventory)
        diameter = inventory.plants.diameter
        height = height_allometry(diameter, state.allometry.height, mode=modes["height_mode"],
            active=inventory.active)
        crown = crown_area(diameter, height, state.allometry.leaf, state.crown,
            spread, state.allometry.crown_reduction, leaf_mode=modes["leaf_mode"],
            active=inventory.active)
        return crown._replace(valid=crown.valid & state.valid)

    leaf_to_root = 1. / jnp.asarray(fates.allometry.root_to_leaf)
    population = dict(root_fraction=roots.values, tissue_parameters=tissue,
        seed_parameters=seeds, surface_profile=surface_profile, leaf_habit=day.habit,
        cold_status=day.state.cold_status, drought_status=day.state.drought_status,
        fragmentation=fragmentation, temperature_scalar=temperature_scalar,
        moisture_scalar=moisture_scalar, dispersal=dispersal)
    recruits = dict(min_height=fates.minimum_height, recruit_leaf_to_root=leaf_to_root,
        pft_leaf_to_root=leaf_to_root, allometry=fates.allometry, crown_parameters=fates.crown,
        spread=spread, leaf_habit=day.habit, cold_status=day.state.cold_status,
        elongation=day.state.elongation,
        root_drop=jnp.broadcast_to(phenology.root_drop_fraction, leaf_to_root.shape),
        stem_drop=jnp.broadcast_to(phenology.stem_drop_fraction, leaf_to_root.shape))
    btran = jnp.where(roots.valid & stress.valid & traits.valid, stress.values, jnp.nan)
    return dict(mortality_parameters=traits.mortality, btran=btran,
        population_options=population, recruitment_options=recruits,
        cohort_controller=controller, crown_geometry=geometry,
        other_disturbance=other_disturbance, landuse_rates=landuse_rates,
        allometry=traits.allometry, reproduction=traits.reproduction,
        turnover=traits.turnover, **modes)
