r"""Laptop acceptance: one source-timed Panama day with two active patches.

The natural Panama cold start allocates three patch slots but activates only
slot 0 (``[True, False, False]``), so patch capacity alone never exercises the
multi-patch source callbacks. Positive treefall cannot help at cold start
because both cold cohorts occupy canopy layer 1 and the native treefall copy
selects only non-top cohorts.

This case therefore builds an explicit two-patch mosaic of the cold primary
patch before the first record. Per-cohort individuals, per-individual pools,
site area, absolute litter/seed stocks and total crown area are conserved.
The split is asymmetric in composition, so the two patch profiles are
distinct and the donor stays above the native ``.005 kgC/m2`` "small" fusion
threshold; the native fusion decision must keep the pair apart. Host patch
histories are copied from the cold primary to both patches and the per-area
litter/seed concentrations are duplicated, exactly as a single-patch initial
condition would imply for a split patch.

The pair then runs the real production Panama cold start, daily FATES
demography, record physics, soil/gas callbacks, optics and monthly ledger for
records 0..48 of the archived 2003-01 forcing. That final record is the
step-end daily gate at TOD 1800 on model day 2 (CTSM's is_beg_curr_day uses
TOD == dtime), so the run crosses the source midnight boundary twice in
model-date terms.

The archived source's first two days contain calendar daylight but exactly
zero FSDS, so accepted day-1 GPP is exactly zero. The test keeps that zero
visible rather than relaxed: it checks the prepared direct/diffuse bands and
the accepted per-cohort gross journal. It then continues the same checkpoint
and compiled step into source day 3, where the prepared daylight has positive
FSDS (790 W/m2 peak), and asserts genuine positive-daylight photosynthesis
and absorbed energy input; its net latent heat is measured and reported
rather than sign-assumed. This is a diagnostic acceptance case, not a
reconstruction or archive-parity claim.

Run explicitly (heavy JAX compilation)::

    CTSM_PANAMA_MULTIPATCH_DAY=1 PYTHONPATH=src:examples:tests \
        JAX_PLATFORMS=cpu JAX_ENABLE_X64=true \
        .venv/bin/python \
        -m pytest -q tests/test_panama_multipatch_day.py -s
"""
import os
import sys
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))


@pytest.mark.skipif(os.environ.get("CTSM_PANAMA_MULTIPATCH_DAY") != "1",
    reason="set CTSM_PANAMA_MULTIPATCH_DAY=1 to run the Panama multi-patch day")
def test_panama_multipatch_crosses_midnight_with_production_callbacks(tmp_path):
    from types import SimpleNamespace

    import panama_replay
    import vegetated_land as host
    from gpu_ctsm.demography.patch_area import patch_numbers
    from gpu_ctsm.demography.patch_profile import (
        patch_fusion_decision, patch_size_profile)
    from gpu_ctsm.driver.cheng_config import (
        build_replay_inputs, config_from_mapping)
    from gpu_ctsm.driver.cheng_records import cheng_record_chunk
    from gpu_ctsm.driver.monthly import initialize_monthly
    from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
    from gpu_ctsm.driver.replay import ReplayCheckpoint, run_replay_chunks
    from gpu_ctsm.driver.soil_bgc_flux import demographic_soil_litter_boundary
    from gpu_ctsm.driver.vegetation_canopy import (
        prepare_patch_vegetation_radiation)
    from gpu_ctsm.io.checkpoint import load_checkpoint, save_checkpoint
    from test_cheng_config import _mapping

    # The isolated copy's panama_replay default FATES path points at the
    # sibling checkout root, so select both pinned files explicitly.
    ctsm = panama_replay.DATA / "reference/ctsm_defaults/ctsm60_params.c260518.nc"
    fates = (panama_replay.DATA.resolve().parents[1]
             / "src/fates/parameter_files/fates_params_default.json")
    if not ctsm.is_file() or not fates.is_file():
        pytest.skip("pinned Panama cold-start inputs unavailable")

    inputs = build_replay_inputs(config_from_mapping(_mapping()))
    prepared = inputs.prepare()
    timestep = int(inputs.forcing.metadata["record_seconds"])
    settings = panama_replay.make_settings(SimpleNamespace(
        native_treefall=True, archive_groundwater=False, site_area=10000., patch_capacity=3,
        soil_groups=panama_replay.SOIL_GROUPS, pft_groups=panama_replay.PFT_GROUPS,
        ctsm_parameters=str(ctsm), fates_parameters=str(fates), fmax_column=21))
    site_area = settings.site_area

    # Source-daylight evidence. The archived 2003-01 forcing has calendar
    # daylight (coszen > 0) on source days 1-2 but exactly zero FSDS, so the
    # prepared direct/diffuse bands are zero there; source day 3 restores
    # positive FSDS. This separates a forcing gap from cold optics/GPP losses.
    shortwave = np.asarray(prepared.fields.direct_shortwave) + np.asarray(
        prepared.fields.diffuse_shortwave)
    coszen = np.asarray(prepared.fields.coszen)
    np.testing.assert_array_equal(shortwave[:96], 0.)
    assert np.any(coszen[:96] > 0.), "source days 1-2 contain daylight"
    assert float(shortwave[96:144].max()) > 0.
    assert np.any((coszen[96:144] > 0.) & (shortwave[96:144].sum(axis=-1) > 0.))

    # The unmodified cold replay is a single active patch in three slots.
    cold = panama_replay.build_native_cold_start(
        inputs, prepared, settings, timestep)
    assert bool(cold.model.valid)
    checkpoint = cold.model.checkpoint
    cold_patches = checkpoint.site.demography
    np.testing.assert_array_equal(cold_patches.active, [True, False, False])
    assert cold_patches.active.size == settings.patch_capacity
    assert int(cold_patches.active.sum()) == 1

    # Controlled two-patch mosaic. Slot 0 holds the higher-structural-carbon
    # PFT, so an asymmetric share keeps the donor above the native small-patch
    # fusion threshold while both profiles remain distinct.
    primary = jax.tree.map(lambda value: value[0], cold_patches)
    donor_share = jnp.array([.85, .15, 0., 0., 0., 0.])
    receiver_share = jnp.array([.15, .85, 0., 0., 0., 0.])
    donor_area = .42 * site_area
    receiver_area = site_area - donor_area

    def split(patch, share, area, identifier):
        weight = jnp.where(patch.cohorts.active, share, 1.)
        return patch._replace(
            identifier=jnp.asarray(identifier, patch.identifier.dtype),
            area=jnp.asarray(area, patch.area.dtype),
            cohorts=patch.cohorts._replace(number=patch.cohorts.number * weight),
            canopy=patch.canopy._replace(
                crown_area=patch.canopy.crown_area * weight))

    donor = split(primary, donor_share, donor_area, 1)
    receiver = split(primary, receiver_share, receiver_area, 2)
    spare = jax.tree.map(lambda value: value[2], cold_patches)
    patches = jax.tree.map(
        lambda a, b, c: jnp.stack((a, b, c)), donor, receiver, spare)
    np.testing.assert_array_equal(patches.active, [True, True, False])
    np.testing.assert_allclose(jnp.sum(patches.area[patches.active]), site_area)
    np.testing.assert_array_equal(
        patches.cohorts.number.sum(axis=0),
        cold_patches.cohorts.number.sum(axis=0))
    np.testing.assert_allclose(
        patches.canopy.crown_area.sum(axis=0),
        cold_patches.canopy.crown_area.sum(axis=0))

    def profile(patch):
        cohorts = patch.cohorts
        return patch_size_profile(
            cohorts.plants.diameter, cohorts.number,
            cohorts.plants.carbon.structural, cohorts.pft, patch.area,
            pft_capacity=2, active=cohorts.active)

    donor_profile = profile(donor)
    receiver_profile = profile(receiver)
    assert bool(donor_profile.valid & receiver_profile.valid)
    donor_density = float(jnp.sum(donor_profile.value))
    receiver_density = float(jnp.sum(receiver_profile.value))
    assert donor_density > .005, "donor must defeat native small-patch fusion"
    assert receiver_density < donor_density
    decision = patch_fusion_decision(
        donor_profile.value, donor.age, donor.landuse, donor.nocomp_label,
        receiver_profile.value, receiver.age, receiver.landuse,
        receiver.nocomp_label, jnp.asarray(0.), nocomp=False, distinct=True)
    assert bool(decision.valid)
    assert not bool(decision.fuse), "controlled mosaic must survive native fusion"

    # Distinct per-patch initial optics: cover-normalized PFT crown shares.
    first_forcing = jax.tree.map(lambda value: value[0], prepared.fields)
    strata = checkpoint.site.clock.geometry.nrad.shape[-2]

    def optics(patch):
        env = host.LeafEnvironment(
            first_forcing.temperature, first_forcing.specific_humidity,
            first_forcing.pressure, first_forcing.co2_partial_pressure,
            first_forcing.oxygen_partial_pressure, 100., .8,
            first_forcing.coszen, first_forcing.direct_shortwave,
            first_forcing.diffuse_shortwave)
        vcmax = panama_replay.gather(cold.member.vcmax25, patch.cohorts)
        traits = host.CanopyTraits(
            vcmax, 1.67 * vcmax, 1e6, 1.5, .00963, 2.43, 2.525e-6, host.RATES)
        return prepare_patch_vegetation_radiation(
            patch, panama_replay.gather(cold.fates.allometry, patch.cohorts),
            panama_replay.gather(cold.fates.crown, patch.cohorts), host.AREA,
            checkpoint.site.patch_topology.spread, host.WIDTHS, host.OPTICS,
            traits, env, strata=strata,
            height_mode=cold.fates.modes["height_mode"],
            leaf_mode=cold.fates.modes["leaf_mode"])

    donor_optics = optics(donor)
    receiver_optics = optics(receiver)
    assert bool(donor_optics.valid) and bool(receiver_optics.valid)
    for patch_optics in (donor_optics, receiver_optics):
        exposed_lai = np.asarray(patch_optics.radiation_geometry.exposed_lai)
        assert np.all(np.isfinite(exposed_lai))
        assert float(exposed_lai.sum()) > 0., "cold canopy must carry leaf area"
    donor_bins = donor_optics.radiation_geometry.canopy_area[0, :, 0]
    receiver_bins = receiver_optics.radiation_geometry.canopy_area[0, :, 0]
    assert abs(float(donor_bins[0] - receiver_bins[0])) > .4

    # Install the mosaic and its per-patch cold optical response.
    old_clock = checkpoint.site.clock
    stacked = jax.tree.map(
        lambda a, b, c: jnp.stack((a, b, c)),
        donor_optics.radiation_geometry, receiver_optics.radiation_geometry,
        jax.tree.map(lambda value: value[2], old_clock.geometry))
    mosaic_clock = cold_radiation_clock(stacked, ground=old_clock.ground)
    assert int(mosaic_clock.step) == 0
    assert mosaic_clock.geometry.nrad.shape[0] == settings.patch_capacity
    assert not np.allclose(
        mosaic_clock.geometry.canopy_area[0],
        mosaic_clock.geometry.canopy_area[1])
    site = checkpoint.site._replace(
        demography=patches,
        patch_topology=checkpoint.site.patch_topology._replace(
            next_identifier=jnp.asarray(
                3, checkpoint.site.patch_topology.next_identifier.dtype),
            patch_numbers=patch_numbers(patches)),
        clock=mosaic_clock)
    checkpoint = checkpoint._replace(site=site)

    # Keep native two-patch per-landuse capacity but suppress new treefall:
    # positive treefall cannot arise from the cold top-layer-only cohorts.
    step_cold = cold._replace(fates=cold.fates._replace(
        treefall=cold.fates.treefall._replace(disturbance_fraction=0.)))
    step, step_site_area = panama_replay.build_replay_step(
        inputs, prepared, settings, step_cold, native_treefall=True)
    assert step_site_area == site_area

    monthly = initialize_monthly(
        jnp.array([0., 31. * 86400.]), panama_replay.history_template())
    assert bool(monthly.valid)
    initial = ReplayCheckpoint(
        checkpoint, monthly.state, jnp.asarray(0, jnp.int32))
    records = cheng_record_chunk(inputs, prepared, 0, 49, coupler="lilac")
    assert int(records.stop[-1]) == 49 * timestep
    assert int(records.stop[-1] % 86400) == timestep

    # Real production callbacks, including all four acceptance budgets.
    advance = panama_replay.advance_record(step)
    state, complete = run_replay_chunks(initial, [records], advance)
    assert complete, "every production record must be accepted"

    # Source midnight clock and date: two daily gates, ending at model day 2.
    assert int(state.records) == 49
    site = state.model.site
    assert int(site.clock.step) == 49
    assert int(site.clock.updates) == 49
    assert int(site.phenology.model_date) == 2
    assert int(state.model.carbon_phase.records) == 49
    assert int(state.model.carbon_phase.time_of_day) == timestep

    # Both patches remain active and distinct through the accepted day.
    np.testing.assert_array_equal(site.demography.active, [True, True, False])
    np.testing.assert_allclose(
        jnp.sum(site.demography.area[site.demography.active]), site_area)
    np.testing.assert_array_equal(
        site.patch_topology.patch_numbers, patch_numbers(site.demography))
    assert np.all(np.asarray(site.clock.response.valid))
    canopy_area = np.asarray(site.clock.geometry.canopy_area)
    assert canopy_area.shape[0] == settings.patch_capacity
    # Patch optical signatures stay distinct through the accepted day.
    donor_bins = canopy_area[0].sum(axis=(0, 2))
    receiver_bins = canopy_area[1].sum(axis=(0, 2))
    assert abs(donor_bins[0] - receiver_bins[0]) > .2
    # Norman's contract: top-stratum first-leaf area sums to one over PFTs.
    donor_top = canopy_area[0, 0, :, 0]
    receiver_top = canopy_area[1, 0, :, 0]
    np.testing.assert_allclose(donor_top.sum(), 1., atol=1e-6)
    np.testing.assert_allclose(receiver_top.sum(), 1., atol=1e-6)

    # Aggregate accepted receipts: one month, 49 records, finite budgets. On
    # this source-dark day the exact zero GPP is expected from the zero FSDS
    # above, and the accepted cohort gross journal must show the same zero.
    ledger = state.monthly
    assert ledger is not None
    np.testing.assert_allclose(ledger.coverage[0], 49 * timestep)
    assert int(ledger.records[0]) == 49
    for name, value in ledger.integrals.items():
        assert np.all(np.isfinite(np.asarray(value[0]))), name
    assert float(ledger.integrals["GPP"][0]) == 0.
    dark_active = np.asarray(
        site.demography.active[:, None] & site.demography.cohorts.active)
    dark_gross = np.asarray(state.model.carbon_phase.buffer.gross)
    assert np.all(dark_gross[dark_active] == 0.), (
        "day 1 has zero accepted gross, not a lost journal entry")

    # Held soil-litter handoff equals the production boundary of the accepted
    # final inventory (the next record's soil BGC consumes this export).
    grid = cold.column.column.grid
    depths = settings.decomposition_layers
    expected = demographic_soil_litter_boundary(
        site.demography, site_area,
        decomp_thickness=grid.thickness[:depths],
        decomp_id=jnp.arange(depths), max_rooting_index=depths,
        wood_cellulose=.7, wood_lignin=.3,
        seed_leaf_chemistry=cold.fates.seeds.leaf_chemistry)
    assert bool(expected.valid)
    np.testing.assert_allclose(
        np.asarray(site.soil_litter_flux), np.asarray(expected.flux),
        rtol=1e-12, atol=0.)
    assert np.any(np.asarray(expected.flux) != 0.)

    # Exact restart of the complete accepted day (clock, optics, litter,
    # monthly ledger and phase counters).
    configuration = {
        "case": "panama-multipatch-day",
        "forcing": "2003-01",
        "records": 49,
        "site_area": site_area,
        "patch_capacity": settings.patch_capacity,
        "native_treefall": True,
    }
    restart = tmp_path / "panama-multipatch-day.npz"
    save_checkpoint(restart, state, configuration)
    restored = load_checkpoint(restart, initial, configuration)
    jax.tree.map(np.testing.assert_array_equal, restored, state)

    # A malformed record boundary (step-end TOD inconsistent with the source
    # clock) is rejected atomically: physical/BGC proposals never escape.
    next_record = jax.tree.map(lambda value: value[0],
        cheng_record_chunk(inputs, prepared, 49, 1, coupler="lilac"))
    invalid = next_record._replace(
        payload=next_record.payload._replace(
            time_of_day=jnp.asarray(
                0, next_record.payload.time_of_day.dtype)))
    proposed, committed, gates, budgets, _ = step(restored, invalid)
    assert not bool(committed)
    assert not bool(jnp.all(gates))
    assert not bool(gates[1]), "source environment commit must reject"
    assert not bool(gates[-1]), "monthly ledger must reject"
    jax.tree.map(np.testing.assert_array_equal, proposed, restored)

    # Continue the same accepted checkpoint and compiled step into source
    # days 2 and 3. Day 2 is still source-dark; day 3 carries the positive
    # daylight FSDS required for a genuine productivity assertion. The chunk
    # start is an absolute record index and the second argument is a count.
    day2 = cheng_record_chunk(inputs, prepared, 49, 47, coupler="lilac")
    day3 = cheng_record_chunk(inputs, prepared, 96, 48, coupler="lilac")
    snapshots = []
    continued, complete = run_replay_chunks(
        restored, [day2, day3], advance, on_chunk=snapshots.append)
    assert complete, "source days 2-3 must be accepted"
    assert len(snapshots) == 2
    after_day2, after_day3 = snapshots
    assert int(after_day2.records) == 96
    assert int(after_day3.records) == 144

    # The monthly GPP journal follows the prepared forcing exactly: zero on
    # both source-dark days, positive only after real day-3 daylight. Per-day
    # deltas keep the zero visible instead of hiding it in a cumulative sum.
    day1_gpp = float(ledger.integrals["GPP"][0])
    day2_gpp = float(after_day2.monthly.integrals["GPP"][0])
    day3_gpp = float(after_day3.monthly.integrals["GPP"][0])
    print(f"accepted GPP gC/m2: day1={day1_gpp} day2={day2_gpp} day3={day3_gpp}")
    assert day1_gpp == 0.
    assert day2_gpp == day1_gpp, "day 2 is also source-dark"
    assert day3_gpp > day2_gpp
    assert day3_gpp > 0.
    day2_gross = np.asarray(after_day2.model.carbon_phase.buffer.gross)
    day2_active = np.asarray(
        after_day2.model.site.demography.active[:, None]
        & after_day2.model.site.demography.cohorts.active)
    assert np.all(day2_gross[day2_active] == 0.), (
        "day 2 accepted gross journal must also be zero")

    np.testing.assert_allclose(after_day2.monthly.coverage[0], 96 * timestep)
    assert int(after_day2.monthly.records[0]) == 96
    np.testing.assert_allclose(after_day3.monthly.coverage[0], 144 * timestep)
    assert int(after_day3.monthly.records[0]) == 144
    for name, value in after_day3.monthly.integrals.items():
        assert np.all(np.isfinite(np.asarray(value[0]))), name

    # Positive-daylight receipts: only day 3 has absorbed shortwave. Net
    # latent heat stays negative for this cold, nearly bare canopy (nighttime
    # condensation exceeds its small daytime transpiration), so no positive
    # sign is claimed for it; the accepted GPP and energy input carry the
    # genuine positive-daylight response.
    day2_integrals = after_day2.monthly.integrals
    day3_integrals = after_day3.monthly.integrals
    latent_day3 = float(day3_integrals["EFLX_LH_TOT"][0]
                        - day2_integrals["EFLX_LH_TOT"][0])
    energy_day3 = float(day3_integrals["energy_input"][0]
                        - day2_integrals["energy_input"][0])
    print(f"day 3 receipts: latent={latent_day3} energy_input={energy_day3}")
    assert np.isfinite(latent_day3)
    assert energy_day3 > 0.

    # Final source clock and accepted carbon on the positive day.
    final_site = continued.model.site
    active = np.asarray(final_site.demography.active)
    exposed_lai = np.asarray(final_site.clock.geometry.exposed_lai)
    growth = np.asarray(continued.model.carbon_phase.buffer.gross)
    growth_active = active[:, None] & np.asarray(
        final_site.demography.cohorts.active)
    print(f"final clock: step={int(final_site.clock.step)} "
          f"model_date={int(final_site.phenology.model_date)} "
          f"tod={int(continued.model.carbon_phase.time_of_day)} "
          f"active={active.tolist()} lai={float(exposed_lai[active].sum())} "
          f"gross_max={float(growth[growth_active].max())}")
    assert int(final_site.clock.step) == 144
    assert int(final_site.clock.updates) == 144
    assert int(final_site.phenology.model_date) == 3
    assert int(continued.model.carbon_phase.records) == 144
    assert int(continued.model.carbon_phase.time_of_day) == 0
    assert np.all(np.asarray(final_site.clock.response.valid))
    canopy_area = np.asarray(final_site.clock.geometry.canopy_area)
    assert active.sum() >= 1
    for slot in np.flatnonzero(active):
        # Norman normalization survives the extended accepted trajectory.
        np.testing.assert_allclose(
            canopy_area[slot, 0, :, 0].sum(), 1., atol=1e-6)
        assert np.all(np.isfinite(exposed_lai[slot]))
        assert np.all(exposed_lai[slot] >= 0.)
    assert float(exposed_lai[active].sum()) > 0.
    assert np.all(np.isfinite(growth[growth_active]))
    assert np.all(growth[growth_active] >= 0.)
    assert np.any(growth[growth_active] > 0.), (
        "positive daylight must reach the accepted cohort carbon journal")
