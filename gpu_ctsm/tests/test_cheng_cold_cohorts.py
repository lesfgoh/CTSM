"""Source cold cohort geometry, pools, memory, and capacity."""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from gpu_ctsm.driver.cheng_cold_cohorts import cold_start_cohorts
from test_growth import ALL


def test_native_cold_cohorts():
    heights = jnp.array([1.1, 1.1 * 2**.6, 1.1])
    density = jnp.array([.1, .3, .2])
    traits = ALL._replace(leaf_elongation=jnp.array([1., .5, 0.]))

    def start(enabled, capacity):
        return cold_start_cohorts(10., enabled, density, heights, traits,
            capacity=capacity, leaf_age_capacity=2, uptake_layers=3,
            height_mode=3, leaf_mode=2, wood_mode=3)

    result = start(jnp.array([True, True, True]), 4)
    assert result.valid
    inventory = result.inventory
    np.testing.assert_array_equal(inventory.pft, [1, 2, 0, -1])
    np.testing.assert_allclose(inventory.number, [3., 2., 1., 0.])
    np.testing.assert_allclose(inventory.plants.diameter, [2., 1., 1., 0.])
    np.testing.assert_array_equal(inventory.plants.phenology.status, [2, 1, 2, 0])
    # Leaf mode 2: .1 * DBH**.8 / 2, with unit trim and no crown damage.
    flushed = .05 * np.array([2., 1., 1.])**.8
    np.testing.assert_allclose(inventory.plants.carbon.leaf[:3, 0],
        flushed * [.5, 0., 1.])
    np.testing.assert_allclose(inventory.plants.carbon.fine_root[:3], flushed * 1.2)
    np.testing.assert_allclose(inventory.plants.carbon.storage[:3], flushed * .5)
    np.testing.assert_array_equal(inventory.plants.carbon.leaf[:, 1], 0.)
    np.testing.assert_array_equal(inventory.memory.year_net_uptake[:3], 999.)
    np.testing.assert_array_equal(inventory.isnew, inventory.active)
    np.testing.assert_allclose(inventory.leaf_to_root_ratio[:3], 1. / 1.2)
    np.testing.assert_array_equal(inventory.memory.respiration.initialized, False)
    np.testing.assert_array_equal(inventory.plants.carbon.reproduction, 0.)
    masked = start(jnp.array([True, False, True]), 2)
    assert masked.valid
    np.testing.assert_array_equal(masked.inventory.pft, [2, 0])
    overflow = start(jnp.array([True, True, True]), 2)
    assert not overflow.valid
    assert not overflow.inventory.active.any()


def test_native_primary_patch_seed_stocks_and_histories():
    from gpu_ctsm.driver.cheng_cold_patch import cold_start_primary_patch
    from test_patch_history import definitions

    enabled = jnp.array([True, False])
    cohorts = cold_start_cohorts(10., enabled, jnp.array([.1, .2]),
        jnp.array([1.1, 1.2]), ALL, capacity=4, leaf_age_capacity=2,
        uptake_layers=3, height_mode=3, leaf_mode=2, wood_mode=3)
    out = cold_start_primary_patch(10., cohorts, enabled, jnp.array([.03, .07]),
        definitions(), 10800., patch_capacity=2, soil_layers=3)
    assert out.valid
    patch = out.patches
    np.testing.assert_array_equal(patch.active, [True, False])
    np.testing.assert_array_equal(patch.area, [10., 0.])
    np.testing.assert_array_equal(patch.age, 0.)
    np.testing.assert_array_equal(patch.litter.seeds.viable, [[.03, 0.], [0., 0.]])
    np.testing.assert_array_equal(patch.litter.seeds.germinated, 0.)
    np.testing.assert_array_equal(patch.extra["histories"].temperature.index[0], 3)
    np.testing.assert_array_equal(patch.extra["histories"].water_stress.mean[0], 1.)
    np.testing.assert_array_equal(out.topology.patch_numbers, [1, -1])
    assert out.topology.spread == 1.

    from gpu_ctsm.biogeochem.allometry import height_allometry
    from gpu_ctsm.biogeophys.vegetation_geometry import CrownParameters, crown_area
    from gpu_ctsm.driver.cheng_cold_patch import organize_cold_start_canopy
    from gpu_ctsm.driver.source_canopy_dynamics import organize_patch_canopy
    from gpu_ctsm.driver.source_disturbance import fuse_source_cohort_memory
    from test_canopy import extra_area, extra_transfer, geometry
    from test_cohort_lifecycle import mapping

    def crown(inventory, spread):
        diameter = inventory.plants.diameter
        height = height_allometry(diameter, ALL.height, mode=3,
            active=inventory.active)
        return crown_area(diameter, height, ALL.leaf, CrownParameters(.3, .5, 0., 1., 1.),
            spread, 0., leaf_mode=2, active=inventory.active)

    def organize(patch, spread):
        return organize_patch_canopy(patch, lambda s: crown(s, spread),
            geometry, mapping, competition_exponent=2., size_tolerance=.01,
            age_tolerance=.4, max_cohorts=4, nclmax=2, pft_capacity=2,
            max_fusion_passes=1, max_layers=3, extra_area_update=extra_area,
            extra_transfer=extra_transfer, extra_fusion=fuse_source_cohort_memory)

    ready = organize_cold_start_canopy(out, 10., .9,
        lambda p, spread: crown(p.cohorts, spread), lambda p: p.cohorts.active,
        organize)
    assert ready.valid
    np.testing.assert_allclose(ready.patches.canopy.crown_area[0, 0], .5)
    np.testing.assert_array_equal(ready.patches.litter.seeds, patch.litter.seeds)

    import vegetated_land as host
    from gpu_ctsm.biogeophys.ground_albedo import cold_ground_albedo
    from gpu_ctsm.driver.cheng_cold_checkpoint import assemble_cold_source_checkpoint
    from gpu_ctsm.driver.cheng_cold_land import cold_start_land
    from gpu_ctsm.driver.cheng_cold_soil import cold_start_soil
    from gpu_ctsm.driver.vegetation_canopy import prepare_patch_vegetation_radiation
    from gpu_ctsm.driver.cheng_cold_biogeochemistry import cold_start_biogeochemistry

    mosaic_ready = ready
    ready = ready._replace(patches=jax.tree.map(lambda x: x[:1], ready.patches),
        topology=ready.topology._replace(patch_numbers=ready.topology.patch_numbers[:1]))
    soil = cold_start_soil(host.GRID, host.HYDRAULICS.porosity, nlevsoi=4,
        use_fates=True, aquifer_water_baseline=100., aquifer_temperature=280.,
        water_table_depth=3.)
    assert soil.valid
    land = cold_start_land(soil, cohort_capacity=4, pft_capacity=2)
    np.testing.assert_array_equal(land.land.canopy, 0.)
    np.testing.assert_array_equal(land.land.surface, 0.)
    np.testing.assert_array_equal(land.land.snow, 0.)
    np.testing.assert_array_equal(land.auxiliary.pft_water_stress, 1.)
    record = jax.tree.map(lambda x: x[24], host.records())
    traits = host.CanopyTraits(50., 83.5, 1e6, 1.5, .00963, 2.43, 2.525e-6, host.RATES)
    env = host.LeafEnvironment(record.temperature, record.specific_humidity, record.pressure,
        record.co2_partial_pressure, record.oxygen_partial_pressure, 100., .8,
        record.coszen, record.direct_shortwave, record.diffuse_shortwave)

    def optics(patch, spread):
        return prepare_patch_vegetation_radiation(patch, ALL, host.CROWN, host.AREA,
            spread, host.WIDTHS, host.OPTICS, traits, env, strata=2,
            height_mode=3, leaf_mode=2)

    stock = np.arange(6.)
    biogeochemistry = cold_start_biogeochemistry([.05, .15, .35], stock,
        np.full(6, 10.), .15, decomposition_layers=3, physical_layers=4)
    np.testing.assert_array_equal(biogeochemistry.soil.pools.carbon,
        np.stack((stock, np.zeros(6), np.zeros(6))))
    np.testing.assert_allclose(biogeochemistry.soil.pools.nitrogen.organic[0], stock / 10., rtol=1e-14)
    np.testing.assert_array_equal(biogeochemistry.soil.pools.nitrogen.nitrate, 0.)
    result = assemble_cold_source_checkpoint(ready, land, biogeochemistry,
        optics, cold_ground_albedo(), pft_capacity=2, start_day_of_year=1,
        start_time_of_day=0., land_timestep=1800., decomposition_layers=3)
    assert result.valid
    checkpoint = result.checkpoint
    np.testing.assert_array_equal(checkpoint.site.land.land.soil.temperature, 272.)
    assert checkpoint.site.clock.step == checkpoint.carbon_phase.records == checkpoint.ledger.records == 0
    assert checkpoint.site.clock.cold_start
    np.testing.assert_array_equal(checkpoint.site.clock.response.albedo, .2)
    np.testing.assert_array_equal(checkpoint.site.patch_roots.root_fraction, 0.)
    mosaic = assemble_cold_source_checkpoint(mosaic_ready, land, biogeochemistry,
        optics, cold_ground_albedo(), pft_capacity=2, start_day_of_year=1,
        start_time_of_day=0., land_timestep=1800., decomposition_layers=3)
    assert mosaic.valid
    model = mosaic.checkpoint
    assert model.site.patch_topology.next_identifier == model.site.demography.identifier[0] + 1
    np.testing.assert_array_equal(model.site.demography.active, [True, False])
    assert model.site.demography.landuse[0] == 1
    assert model.site.clock.geometry.nrad.shape == (2, 2, 2)
    assert model.carbon_phase.buffer.gross.shape == (2, 4)
    assert model.site.patch_roots.root_fraction.shape == (2, 4)
    np.testing.assert_array_equal(model.site.land.auxiliary.canopy_water.liquid, [0., 0.])


def test_pinned_fates_file_supplies_initial_cohort_inputs():
    from pathlib import Path
    from gpu_ctsm.driver.cheng_fates_traits import (
        cheng_fusion_geometry, map_fates_cold_traits, map_fates_seed_litter, read_fates_cold_traits,
    )

    root = Path(__file__).resolve().parents[2]
    path = root / "src/fates/parameter_files/fates_params_default.json"
    names = ("broadleaf_hydrodecid_tropical_tree", "broadleaf_evergreen_tropical_tree")
    traits = read_fates_cold_traits(path, names)
    assert traits.pft_names == names
    np.testing.assert_array_equal(traits.density, [.2, .2])
    np.testing.assert_array_equal(traits.minimum_height, [1.3, 1.3])
    np.testing.assert_array_equal(traits.seed, 0.)
    assert len(traits.source_sha256) == 64
    assert traits.treefall.disturbance_fraction == 1.
    assert traits.treefall.understory_death == .55983
    cohorts = cold_start_cohorts(10., jnp.array([True, True]), traits.density,
        traits.minimum_height, traits.allometry, capacity=3, leaf_age_capacity=1,
        uptake_layers=2, **traits.modes)
    assert cohorts.valid
    np.testing.assert_array_equal(cohorts.inventory.number, [2., 2., 0.])
    assert traits.modes["height_mode"] == 5
    np.testing.assert_allclose(traits.allometry.woody.branch_fraction, .33)
    raw = traits.allometry.height
    diameter = (1.3 * raw.p3 / (raw.p1 - 1.3))**(1. / raw.p2)
    np.testing.assert_allclose(cohorts.inventory.plants.diameter[:2], diameter[::-1])
    mapped = jax.jit(lambda inventory: map_fates_cold_traits(traits, inventory))(cohorts.inventory)
    assert mapped.valid
    np.testing.assert_array_equal(mapped.mortality.size_rate, 0.)
    np.testing.assert_array_equal(mapped.mortality.age_inflection[:2], 9.9e32)
    np.testing.assert_array_equal(mapped.turnover.leaf_lifetime[:, 0], [1.5, 1., 0.])
    np.testing.assert_array_equal(mapped.mortality.background[:2], traits.mortality.background[::-1])
    tree = jax.tree.map(lambda x: x[0], cohorts.inventory)
    fused = tree._replace(number=2. * tree.number)
    geometry = jax.jit(lambda a, b: cheng_fusion_geometry(a, a, b, traits, .5, 0.))(tree, fused)
    assert geometry.valid
    np.testing.assert_allclose(geometry.diameter, tree.plants.diameter, rtol=1e-10)
    np.testing.assert_allclose(geometry.crown_area, geometry.original_crown_area, rtol=1e-10)
    seeds, tissue = map_fates_seed_litter(traits, cohorts.inventory,
        woody=jnp.ones(2, bool), external_import=jnp.zeros(2),
        dispersal_fraction=jnp.zeros(2), disturbance_fraction=1.)
    np.testing.assert_array_equal(seeds.decay_rate, [.51, .51])
    np.testing.assert_array_equal(seeds.germination_rate, [.5, .5])
    np.testing.assert_array_equal(tissue.leaf_chemistry,
        [[.25, .5, .25], [.25, .5, .25], [0., 0., 0.]])

    from types import SimpleNamespace
    from gpu_ctsm.biogeochem.cohort_phenology import CohortPhenologyParameters
    from gpu_ctsm.biogeochem.phenology_memory import cold_site_phenology
    from gpu_ctsm.driver.cheng_cold_patch import cold_start_primary_patch
    from source_environmental_record import cheng_daily_patch_options
    from test_patch_history import definitions

    cold = cold_start_primary_patch(10., cohorts, jnp.ones(2, bool), traits.seed,
        definitions(), 0., patch_capacity=1, soil_layers=2)
    patch = jax.tree.map(lambda x: x[0], cold.patches)
    day = SimpleNamespace(habit=jnp.ones(2, dtype=int),
        state=cold_site_phenology(2, 1).state)
    phenology = CohortPhenologyParameters(day.habit, jnp.ones(2, bool),
        0., jnp.zeros(2), jnp.zeros(2), 1.)
    options = cheng_daily_patch_options(patch, day, traits,
        jnp.array([[.2, .8], [.7, .3]]), phenology, spread=1.,
        surface_profile=jnp.ones(2) / 2., fragmentation=None,
        temperature_scalar=jnp.ones(2), moisture_scalar=jnp.ones(2),
        external_seed_import=jnp.zeros(2), dispersal_fraction=jnp.zeros(2),
        disturbance_fraction=1., other_disturbance=jnp.zeros(3),
        landuse_rates=jnp.zeros(1))
    np.testing.assert_array_equal(options["btran"], [1., 1., 0.])
    np.testing.assert_array_equal(options["population_options"]["root_fraction"],
        [[.7, .3], [.2, .8], [0., 0.]])
    assert options["height_mode"] == 5
    assert options["crown_geometry"](patch.cohorts).valid.all()

    from gpu_ctsm.driver.cheng_cold_patch import create_cheng_treefall_patch
    from gpu_ctsm.driver.source_disturbance import donate_cheng_treefall_patch

    inventory = patch.cohorts
    extra = inventory.memory.extra
    mortality = jax.tree.map(jnp.zeros_like, extra.mortality)._replace(
        total=jnp.where(inventory.active, .2, 0.))
    extra = extra._replace(mortality=mortality, mortality_initialized=inventory.active)
    inventory = inventory._replace(canopy_layer=inventory.canopy_layer.at[1].set(2),
        memory=inventory.memory._replace(extra=extra))
    donor = patch._replace(cohorts=inventory, layers=jnp.array(2, jnp.int32))
    receiver = create_cheng_treefall_patch(patch, jnp.array(1.), 1, -9999, 2,
                                           definitions(), 0.)
    assert receiver.valid
    roots = jnp.array([[.2, .8], [.7, .3]])
    moved = jax.jit(lambda a, b: donate_cheng_treefall_patch(
        a, b, 1., traits, roots, jnp.ones(2, bool)))(donor, receiver.patch)
    assert moved.valid
    np.testing.assert_allclose(moved.receiver.cohorts.number[0], .2 * (1. - .55983))
    assert abs(moved.carbon_residual) < 1e-10


def test_panama_cold_checkpoint_uses_pinned_sources_and_member(tmp_path):
    import os
    from dataclasses import replace

    native_treefall = os.environ.get("CTSM_PANAMA_NATIVE_TREEFALL") == "1"
    import json
    import pytest
    import vegetated_land as host
    from gpu_ctsm.biogeochem.allometry import height_allometry
    from gpu_ctsm.biogeophys.vegetation_geometry import crown_area
    from gpu_ctsm.driver.cheng_cold_patch import organize_cold_start_canopy
    from gpu_ctsm.driver.cheng_cold_start import ChengColdSettings, build_cheng_cold_start
    from gpu_ctsm.driver.cheng_config import build_replay_inputs, config_from_mapping
    from gpu_ctsm.driver.source_canopy_dynamics import organize_patch_canopy
    from gpu_ctsm.driver.source_disturbance import fuse_source_cohort_memory
    from gpu_ctsm.driver.vegetation_canopy import prepare_patch_vegetation_radiation
    from test_canopy import extra_area, extra_transfer, geometry
    from test_cheng_config import REFERENCE, _mapping
    from test_cohort_lifecycle import mapping
    from test_patch_history import definitions

    ctsm = REFERENCE / "ctsm_defaults/ctsm60_params.c260518.nc"
    if not ctsm.is_file():
        pytest.skip("pinned CTSM inputdata file unavailable")
    fates = REFERENCE.parents[2] / "src/fates/parameter_files/fates_params_default.json"
    tropical = "broadleaf_evergreen_tropical_tree"
    settings = ChengColdSettings(str(ctsm), str(fates), (1, 1, 2, 2, 3, 3, 4, 4, 5, 5),
        ("early", "late"), (tropical, tropical), 21, 1., 10, 10, 6, 1, 3, 274., False)
    inputs = build_replay_inputs(config_from_mapping(
        _mapping(forcing_files=("2003-01.nc", "2003-02.nc"))))
    prepared = inputs.prepare()

    def gather(pft_traits, inventory):
        index = jnp.where(inventory.active, inventory.pft, 0)
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (2,))[index], pft_traits)

    def organize(cold, fates, member, column):
        def crown(cohorts, spread):
            allom = gather(fates.allometry, cohorts)
            diameter = cohorts.plants.diameter
            active = cohorts.active
            height = height_allometry(diameter, allom.height, mode=5, active=active)
            return crown_area(diameter, height, allom.leaf, gather(fates.crown, cohorts),
                spread, 0., leaf_mode=2, active=active)

        def litter(cohorts):
            _, traits = mapping(cohorts)
            roots = member.root_fractions(column.column.grid.interfaces, active_layers=10)[:, :10]
            return roots[jnp.where(cohorts.active, cohorts.pft, 0)], traits

        def patch_canopy(patch, spread):
            return organize_patch_canopy(patch, lambda s: crown(s, spread),
                geometry, litter, competition_exponent=2., size_tolerance=.01,
                age_tolerance=.4, max_cohorts=6, nclmax=2, pft_capacity=2,
                max_fusion_passes=1, max_layers=3, extra_area_update=extra_area,
                extra_transfer=extra_transfer, extra_fusion=fuse_source_cohort_memory)

        return organize_cold_start_canopy(cold, jnp.sum(cold.patches.area), .9,
            lambda p, s: crown(p.cohorts, s), lambda p: p.cohorts.active, patch_canopy)

    def optics(patch, spread, fates, member, record):
        env = host.LeafEnvironment(record.temperature, record.specific_humidity, record.pressure,
            record.co2_partial_pressure, record.oxygen_partial_pressure, 100., .8,
            record.coszen, record.direct_shortwave, record.diffuse_shortwave)
        vcmax = gather(member.vcmax25, patch.cohorts)
        traits = host.CanopyTraits(vcmax, 1.67 * vcmax, 1e6, 1.5, .00963, 2.43,
            2.525e-6, host.RATES)
        return prepare_patch_vegetation_radiation(patch,
            gather(fates.allometry, patch.cohorts), gather(fates.crown, patch.cohorts),
            host.AREA, spread, host.WIDTHS, host.OPTICS, traits, env, strata=2,
            height_mode=5, leaf_mode=2)

    cold = build_cheng_cold_start(inputs, prepared, settings, definitions(update_period=1800.),
        organize=organize, prepare_optics=optics)
    assert cold.model.valid
    checkpoint = cold.model.checkpoint
    np.testing.assert_array_equal(checkpoint.site.land.land.soil.temperature, 272.)
    np.testing.assert_array_equal(checkpoint.site.demography.cohorts.number[0, :2], [.2, .2])
    assert checkpoint.site.clock.step == 0
    assert checkpoint.site.patch_roots.root_fraction.shape == (1, 10)
    assert json.loads(json.dumps(cold.manifest))["reconstructed_initialization"]["settings"]["fmax_column"] == 21
    from gpu_ctsm.io.checkpoint import load_checkpoint, save_checkpoint

    restart = tmp_path / "panama-cold.npz"
    save_checkpoint(restart, checkpoint, cold.manifest)
    restored = load_checkpoint(restart, checkpoint, cold.manifest)
    jax.tree.map(np.testing.assert_array_equal, restored, checkpoint)

    from gpu_ctsm.driver.cheng_ctsm_traits import read_ctsm_cold_traits
    from gpu_ctsm.driver.cheng_records import cheng_record_chunk, iter_cheng_record_chunks
    from gpu_ctsm.driver.cheng_soil_grid import cheng_ground_optics

    grid = cold.column.column.grid
    column = host.VegetatedColumn(grid, cold.member.hydraulics, cold.column.thermal, 10)
    roots = cold.member.root_fractions(grid.interfaces, active_layers=10)
    patch = jax.tree.map(lambda x: x[0], checkpoint.site.demography)
    vcmax = gather(cold.member.vcmax25, patch.cohorts)
    canopy = host.VegetatedCanopy(gather(cold.fates.allometry, patch.cohorts),
        gather(cold.fates.crown, patch.cohorts), host.AREA, host.WIDTHS, host.OPTICS,
        host.CanopyTraits(vcmax, 1.67 * vcmax, 1e6, 1.5, .00963, 2.43, 2.525e-6, host.RATES),
        cold.fates.modes["height_mode"], cold.fates.modes["leaf_mode"])
    defaults = read_ctsm_cold_traits(ctsm)
    lateral, perched = defaults.drainage.bind(
        bedrock_layer=10, slope_degrees=inputs.static.topography["SLOPE"])
    records = cheng_record_chunk(inputs, prepared, 0, 2, coupler="lilac")

    @jax.jit
    def advance(land, clock, payload):
        out = host.integrate(land, patch.cohorts.plants, payload.forcing,
            pft_profiles=roots, radiation_clock=clock, max_attempts=32,
            phase_change_model="clapp_hornberger", non_aquifer_parameters=lateral,
            perched_parameters=perched, record_journals=True, patch=patch,
            strata=2, spread=checkpoint.site.patch_topology.spread, column=column,
            canopy=canopy)
        out = host.update_record_temperature(out)
        return host.finish_clocked_record(out, land, patch.cohorts.plants, payload.forcing,
            payload.next_forcing, clock, payload.doalb, strata=2, patch=patch,
            spread=checkpoint.site.patch_topology.spread, column=column, canopy=canopy,
            next_optics=canopy.optics, next_ground=lambda state, _: cheng_ground_optics(
                inputs.static, grid, state))

    from gpu_ctsm.driver.biogeochemical_record import BiogeochemicalRecordCheckpoint
    from gpu_ctsm.driver.cheng_methane_site import read_cheng_methane_site
    from gpu_ctsm.driver.cheng_soil_methane import cheng_soil_methane_inputs
    from gpu_ctsm.driver.cheng_soil_reactions import cheng_soil_reactions
    from gpu_ctsm.driver.clocked_carbon_day import initialize_clocked_carbon_day
    from gpu_ctsm.driver.physical_biogeochemical_record import accept_physical_biogeochemical_record

    weights = REFERENCE.parent / "generated/methane_tws/weights.nc"
    parameter_dir = ctsm.parent
    methane_paths = (parameter_dir / "finundated_inversiondata_0.9x1.25_c170706.nc",
        parameter_dir / "finundated_inversiondata_0.9x1_ESMFmesh_cdf5_130621.nc", weights)
    if not all(path.is_file() for path in methane_paths):
        pytest.skip("pinned methane mapping inputs unavailable")
    methane_site = read_cheng_methane_site(inputs, *methane_paths)
    reactions = cheng_soil_reactions(cold.column, cold.member, defaults,
        carbon_litter=jnp.zeros((3, 10)), nitrogen_litter=jnp.zeros((3, 10)),
        ammonium_import=jnp.zeros(10), nitrate_import=jnp.zeros(10))
    day = initialize_clocked_carbon_day(restored.site.land, restored.site.clock,
        restored.carbon_phase.buffer)
    bgc = BiogeochemicalRecordCheckpoint(day, restored.biogeochemistry)

    @jax.jit
    def advance_bgc(old, packet, record):
        methane_inputs = cheng_soil_methane_inputs(cold.column, cold.member,
            defaults, reactions, methane_site, record, ground_conductance=.005,
            microtopography_sigma=.05, surface_fraction=0., active_layer=0.,
            previous_active_layer=0., bedrock_layer=10)
        return accept_physical_biogeochemical_record(old, packet, methane_inputs,
            packet.interval.endpoint.water, grid, cold.member.hydraulics,
            physical_timestep=1800., ground_temperature=packet.interval.state.land.soil.temperature[0],
            supplemental_nitrogen=True)

    land, clock = restored.site.land, restored.site.clock
    for index in range(2):
        payload = jax.tree.map(lambda x: x[index], records.payload)
        packet = advance(land, clock, payload)
        assert packet.committed, f"Panama physical and optical record {index + 1}"
        assert abs(packet.interval.water_residual) < 1e-7
        assert abs(packet.interval.energy_residual) < 1e-4
        reaction = advance_bgc(bgc, packet, payload.forcing)
        assert reaction.committed, f"Panama soil/methane record {index + 1}"
        assert abs(reaction.biogeochemistry.carbon_residual) < 1e-8
        assert abs(reaction.biogeochemistry.nitrogen_residual) < 1e-9
        bgc = reaction.checkpoint
        land, clock = packet.interval.state, packet.clock
    assert bgc.day.clock.step == 2
    assert clock.step == 2
    assert clock.updates == 2
    assert not clock.initial_defaults
    np.testing.assert_allclose(clock.ground.direct,
        cheng_ground_optics(inputs.static, grid, land).direct, rtol=1e-14)

    from gpu_ctsm.biogeochem.cohort_phenology import CohortPhenologyParameters
    from gpu_ctsm.demography.patch_spawn_cleanup import cleanup_spawn_patch
    from gpu_ctsm.driver.cheng_fates_traits import cheng_fusion_geometry, map_fates_seed_litter
    from gpu_ctsm.driver.source_environment_record import (
        prepare_source_environment_record, prepare_source_site_phenology,
    )
    from gpu_ctsm.state.litter import FragmentationParameters
    from source_environmental_record import advance_tropical_demographic_patch, cheng_daily_patch_options
    from test_environmental_cohort_phenology import setup as phenology_setup

    payload = jax.tree.map(lambda x: x[0], records.payload)
    first = advance(restored.site.land, restored.site.clock, payload)
    # The physical-seam test has already updated the interval summary.
    # The actual source record producer normally performs this update itself.
    state = first.interval.state
    raw = first.interval._replace(state=state._replace(auxiliary=state.auxiliary._replace(
        temperature_summary=restored.site.land.auxiliary.temperature_summary)))
    window = prepare_source_environment_record(restored.site, restored.carbon_phase,
        raw, payload.time_of_day, active=patch.cohorts.active)
    assert window.valid and window.carbon.due
    patch = patch._replace(extra={"histories": jax.tree.map(
        lambda x: x[0], window.patch_histories)})
    _, _, phenology, _, _ = phenology_setup()
    habit = jnp.ones(2, dtype=jnp.int32)
    phenology = phenology._replace(habit=habit)
    canopy_area = jnp.atleast_1d(jnp.sum(patch.canopy.crown_area))
    day = prepare_source_site_phenology(restored.site, window, inputs.static.latitude,
        payload.day_of_year, phenology, canopy_area, grid, cold.member.hydraulics,
        roots, 10, hydrologic_layers=10)
    assert day.valid
    woody = jnp.ones(2, dtype=bool)
    cohorts_phenology = CohortPhenologyParameters(habit, woody, 0., 0., 0., 1.)
    # Explicit provisional fragmentation and no treefall for this patch check.
    fragmentation = FragmentationParameters(jnp.array([.52, .383, .383, .19]), 1., 10)
    flags = dict(woody=woody, external_import=jnp.zeros(2), dispersal_fraction=jnp.zeros(2),
        disturbance_fraction=0.)
    def litter_mapping(inventory):
        _, tissue = map_fates_seed_litter(cold.fates, inventory, **flags)
        index = jnp.where(inventory.active, inventory.pft, 0)
        return jnp.where(inventory.active[:, None], roots[index, :10], 0.), tissue

    def cleanup(candidate):
        return cleanup_spawn_patch(candidate, daily_geometry, litter_mapping, pft_capacity=2,
            nclmax=2, size_tolerance=.01, age_tolerance=.4, max_cohorts=6,
            max_fusion_passes=1, extra_fusion=fuse_source_cohort_memory)

    def daily_geometry(current, donor, fused):
        return cheng_fusion_geometry(current, donor, fused, cold.fates,
            restored.site.patch_topology.spread, 0.)

    def daily_options(patch, day, disturbance_fraction=0.):
        return cheng_daily_patch_options(patch, day, cold.fates, roots[:, :10],
            cohorts_phenology, spread=restored.site.patch_topology.spread,
            surface_profile=jnp.ones(10) / 10., fragmentation=fragmentation,
            temperature_scalar=jnp.ones(10), moisture_scalar=jnp.ones(10),
            external_seed_import=jnp.zeros(2), dispersal_fraction=jnp.zeros(2),
            disturbance_fraction=disturbance_fraction, other_disturbance=jnp.zeros(3),
            landuse_rates=jnp.zeros(1))
    def daily(patch, window, day):
        return advance_tropical_demographic_patch(patch, window, day, cleanup=cleanup,
            **daily_options(patch, day))

    daily = jax.jit(daily)(patch, window, day)
    assert daily.valid
    np.testing.assert_allclose(daily.patch.cohorts.age[:2], 1. / 365.)

    from gpu_ctsm.demography.patch_fusion import fuse_patch_cohorts
    from gpu_ctsm.driver.cheng_cold_patch import create_cheng_treefall_patch
    from gpu_ctsm.driver.source_disturbance import (
        donate_cheng_treefall_patch, fuse_source_patch_history,
    )
    from source_environmental_record import advance_tropical_demographic_day, make_cheng_replay_step

    if native_treefall:
        settings = replace(settings, site_area=10000., patch_capacity=3)
        cold = build_cheng_cold_start(inputs, prepared, settings, definitions(update_period=1800.),
            organize=organize, prepare_optics=optics)
        assert cold.model.valid
        restored = cold.model.checkpoint
    site_area = settings.site_area
    treefall_fraction = cold.fates.treefall.disturbance_fraction if native_treefall else 0.

    def transfer(donor, receiver, area):
        return donate_cheng_treefall_patch(donor, receiver, area, cold.fates,
                                           roots[:, :10], woody, enabled=native_treefall)

    def fuse(candidate):
        return fuse_patch_cohorts(candidate, daily_geometry, pft_capacity=2,
            size_tolerance=.01, age_tolerance=.4, max_cohorts=6, max_passes=1,
            extra_fusion=fuse_source_cohort_memory)

    depths = grid.thickness[:10]
    def full_day(site, prepared, payload):
        cover = jnp.sum(site.demography.canopy.crown_area, axis=-1)
        phen = prepare_source_site_phenology(site, prepared, inputs.static.latitude,
            payload.day_of_year, phenology, cover, grid, cold.member.hydraulics,
            roots, 10, hydrologic_layers=10)
        def create(area, landuse, label, identifier):
            return create_cheng_treefall_patch(patch, area, landuse, label, identifier,
                definitions(update_period=1800.), payload.time_of_day)

        return advance_tropical_demographic_day(site, prepared, phen,
            lambda _, current, window, day: daily_options(current, day, treefall_fraction),
            site_area=site_area, create_patch=create, transfer=transfer,
            cleanup=cleanup, cohort_fusion=fuse, canopy_update=None,
            litter_boundary=dict(decomp_thickness=depths, decomp_id=jnp.arange(10),
                max_rooting_index=10, wood_cellulose=.7, wood_lignin=.3,
                seed_leaf_chemistry=cold.fates.seeds.leaf_chemistry),
            structure_options=dict(pft_capacity=2, driver_landuse=jnp.ones(1),
                min_landuse_fraction=.001, maxpatches_by_landuse=(2 if native_treefall else 1,),
                profile_tolerance=0., max_fusion_passes=1,
                patch_extra=fuse_source_patch_history))

    def traits_for(current):
        result = canopy._replace(
            allometry=gather(cold.fates.allometry, current.cohorts),
            crown=gather(cold.fates.crown, current.cohorts))
        vcmax = gather(cold.member.vcmax25, current.cohorts)
        return result._replace(traits=canopy.traits._replace(
            vcmax25top=vcmax, jmax25top=1.67*vcmax))

    def bgc_inputs(candidate, payload):
        inventory = candidate.demography
        return cheng_soil_methane_inputs(cold.column, cold.member, defaults,
            reactions, methane_site, payload.forcing, ground_conductance=.005,
            microtopography_sigma=.05, surface_fraction=0., active_layer=0.,
            previous_active_layer=0., bedrock_layer=10,
            patch_weight=jnp.where(inventory.active, inventory.area / site_area, 0.),
            patch_vegetated=inventory.active & jnp.any(inventory.cohorts.active, axis=1))

    from gpu_ctsm.driver.monthly import initialize_monthly, extend_monthly
    from gpu_ctsm.driver.replay import (
        ReplayCheckpoint, demographic_gpp_integral, run_replay_chunks,
    )

    requested_count = os.environ.get("CTSM_PANAMA_DIAGNOSTIC_RECORDS")
    count = 2 if requested_count is None else int(requested_count)
    month_seconds = 31 * 86400
    february = 59 * 86400
    assert 2 <= count < february // 1800
    monthly = initialize_monthly(jnp.array([0., month_seconds]), {
        "water_input": 0., "water_loss": 0., "energy_input": 0., "energy_output": 0., "GPP": 0.})
    assert monthly.valid
    replay = ReplayCheckpoint(restored, monthly.state, jnp.array(0, jnp.int32))
    resume_path = os.environ.get("CTSM_PANAMA_DIAGNOSTIC_CHECKPOINT")
    replay_manifest = {
        "cold_start": cold.manifest,
        "configuration": "panama-snow-free-single-patch-diagnostic-v1",
        "coupler": "lilac",
        "monthly_bounds_seconds": [0, month_seconds],
    }
    first_record = 0
    output_path = resume_path
    if count * 1800 > month_seconds and resume_path is not None:
        output_path = str(resume_path) + ".february.npz"
        if os.path.isfile(output_path):
            resume_path = output_path
            extended = extend_monthly(replay.monthly, [february])
            assert extended.valid
            replay = replay._replace(monthly=extended.state)
            replay_manifest["monthly_bounds_seconds"].append(february)
    if resume_path is not None and os.path.isfile(resume_path):
        replay = load_checkpoint(resume_path, replay, replay_manifest)
        first_record = int(replay.records)
        assert first_record == int(replay.model.site.clock.step)
        assert float(replay.monthly.next_time) == first_record * 1800
        assert 0 <= first_record <= count
    if count * 1800 > month_seconds and replay.monthly.bounds.size == 2:
        extended = extend_monthly(replay.monthly, [february])
        assert extended.valid
        replay = replay._replace(monthly=extended.state)
        replay_manifest["monthly_bounds_seconds"].append(february)

    def history(old, out):
        interval = out.record.interval
        return dict(water_input=interval.water_input, water_loss=interval.water_loss,
            energy_input=interval.energy_input, energy_output=interval.energy_output,
            GPP=demographic_gpp_integral(old.demography,
                interval.integrated_rates.carbon.gross, site_area))

    step = make_cheng_replay_step(column=column, drainage=lateral, perched=perched,
        roots=roots, aboveground=cold.fates.allometry.woody.aboveground_fraction,
        woody=woody, site_area=site_area, canopy_config=traits_for, daily=full_day,
        soil_methane=bgc_inputs, next_ground=lambda state, _: cheng_ground_optics(
            inputs.static, grid, state), history=history)

    if first_record < count:
        chunks = iter_cheng_record_chunks(inputs, prepared, first_record, count,
                                          chunk_size=48, coupler="lilac")
        def advance_record(state, record):
            proposed, accepted, gates, residual = step(state, record)
            assert accepted, (int(state.records) + 1, gates, residual)
            assert np.all(np.abs(residual) < [1e-7, 1e-4, 1e-8, 1e-9])
            return proposed, accepted

        def publish(state):
            if output_path is not None:
                save_checkpoint(output_path, state, replay_manifest)
            if requested_count is not None:
                print(f"Panama accepted {int(state.records)}/{count} records", flush=True)

        replay, complete = run_replay_chunks(replay, chunks, advance_record, on_chunk=publish)
        assert complete
    assert replay.model.site.clock.step == count
    bounds = np.asarray(replay.monthly.bounds)
    np.testing.assert_array_equal(replay.monthly.coverage,
        np.clip(count * 1800 - bounds[:-1], 0, np.diff(bounds)))
    assert np.isfinite(replay.monthly.integrals["GPP"]).all()
    assert replay.model.site.phenology.model_date == (count - 1) // 48 + 1
    if native_treefall:
        patches = replay.model.site.demography
        # A small new patch may merge back during native daily cleanup.
        assert replay.model.site.patch_topology.next_identifier > restored.site.patch_topology.next_identifier
        np.testing.assert_allclose(jnp.sum(jnp.where(patches.active, patches.area, 0.)), site_area)
    else:
        np.testing.assert_allclose(replay.model.site.demography.cohorts.age[0, :2],
                                   replay.model.site.phenology.model_date / 365.)
