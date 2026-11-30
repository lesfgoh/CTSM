"""Focused checks for archived heat/runoff terms in the Panama ledger."""
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import panama_replay

from gpu_ctsm.driver.deferred_non_aquifer_record import (
    DeferredRecordRates, add_deferred_liquid_runoff, add_deferred_record_runoff,
)
from gpu_ctsm.driver.fractional_land import column_turbulent_fluxes, liquid_runoff
from gpu_ctsm.driver.monthly import accumulate_monthly, initialize_monthly, monthly_means
from gpu_ctsm.driver.replay import ReplayCheckpoint
from gpu_ctsm.driver.vegetation_snow_record import (
    SurfaceFluxRecordRates, SurfaceShortwaveRecordRates, VegetationRecordRates,
    surface_flux_record_rates, surface_flux_record_template,
    surface_shortwave_record_rates, vegetation_record_rate_template,
    vegetation_record_rates,
)
from gpu_ctsm.io.checkpoint import load_checkpoint, save_checkpoint
from gpu_ctsm.io.cheng_history import ChengMonthlyHistory, compare_cheng_monthly_history
from gpu_ctsm.radiation.shortwave import PatchShortwaveFluxes


def test_surface_fluxes_sum_column_components_and_preserve_sign():
    sensible, latent = column_turbulent_fluxes(
        jnp.array(8.), jnp.array(-3.), jnp.array(2.), jnp.array(1.))
    runoff = liquid_runoff(jnp.array(2e-5), jnp.array(3e-5))
    np.testing.assert_allclose([sensible, latent, runoff], [10., -2., 5e-5])
    # Dew/condensation stays negative; no absolute value or clipping.
    assert latent < 0.


def test_shortwave_receipt_reads_patch_terms_and_closes_energy():
    # Broadband incident is the atmospheric record, not a patch reconstruction.
    direct = jnp.array([4., 2.])
    diffuse = jnp.array([1., 3.])
    patch = PatchShortwaveFluxes(
        reflected=jnp.array([6., 4.]),
        canopy_absorbed=jnp.array([1., 1.]),
        ground_absorbed=jnp.array([4., 5.]),
        budget_error=jnp.array([-5.5, -5.5]), valid=jnp.array(True))
    rates = surface_shortwave_record_rates(direct, diffuse, patch)
    np.testing.assert_allclose(
        [rates.incident, rates.reflected, rates.absorbed], [10., 10., 11.])
    # Reflected is read directly. It is not recomputed as incident-absorbed
    # (which would be -1 here) and it is not taken from the budget residual.
    assert rates.reflected == 10.
    np.testing.assert_allclose(rates.incident - rates.reflected - rates.absorbed,
                               jnp.sum(patch.budget_error))


def test_shortwave_receipt_area_weights_active_multi_patch_fluxes():
    patch = PatchShortwaveFluxes(
        reflected=jnp.array([[4., 2.], [2., 2.], [jnp.nan, jnp.nan]]),
        canopy_absorbed=jnp.array([[1., 1.], [2., 3.], [jnp.nan, jnp.nan]]),
        ground_absorbed=jnp.array([[1., 1.], [1., 0.], [jnp.nan, jnp.nan]]),
        budget_error=jnp.zeros((3, 2)), valid=jnp.array([True, True, False]))
    rates = surface_shortwave_record_rates(
        jnp.array([4., 2.]), jnp.array([1., 3.]), patch,
        weight=jnp.array([.6, .4, 0.]))
    # Incident stays atmospheric; reflected/absorbed use active patch area.
    # Both active patches close, so the area-weighted receipt closes too.
    np.testing.assert_allclose(
        [rates.incident, rates.reflected, rates.absorbed], [10., 5.2, 4.8])
    np.testing.assert_allclose(
        rates.incident - rates.reflected - rates.absorbed, 0., atol=1e-13)


def test_exposed_area_indices_use_counted_bins_and_patch_weights():
    patch = PatchShortwaveFluxes(
        jnp.zeros((2, 2)), jnp.zeros((2, 2)), jnp.zeros((2, 2)),
        jnp.zeros((2, 2)), jnp.ones(2, dtype=bool))
    geometry = SimpleNamespace(
        nrad=jnp.array([[[1]], [[0]]]),
        canopy_area=jnp.array([[[[.5, jnp.nan]]], [[[jnp.nan, jnp.nan]]]]),
        exposed_lai=jnp.array([[[[4., jnp.nan]]], [[[jnp.nan, jnp.nan]]]]),
        exposed_sai=jnp.array([[[[.4, jnp.nan]]], [[[jnp.nan, jnp.nan]]]]))
    rates = surface_shortwave_record_rates(
        jnp.zeros(2), jnp.zeros(2), patch, geometry=geometry,
        weight=jnp.array([.75, .25]))
    np.testing.assert_allclose(rates.exposed_leaf_area_index, .75 * 2. + .25 * .1)
    np.testing.assert_allclose(rates.exposed_stem_area_index, .75 * .2 + .25 * .1)


def test_accepted_substep_shortwave_rates_integrate_only_accepted_steps():
    from gpu_ctsm.driver.evolving_interval import evolving_interval_step
    from test_evolving_interval import initial, melt, storage

    template = SurfaceFluxRecordRates(
        jnp.zeros(()), jnp.zeros(()), jnp.zeros(()),
        SurfaceShortwaveRecordRates(jnp.zeros(()), jnp.zeros(()), jnp.zeros(())))

    def advance(state, elapsed, dt):
        proposal = melt(1000., maximum=600.)(state, elapsed, dt)
        incident = 1e-3 * (elapsed + .5 * dt)
        rates = SurfaceFluxRecordRates(
            jnp.zeros(()), jnp.zeros(()), jnp.zeros(()),
            SurfaceShortwaveRecordRates(incident, .3 * incident, .7 * incident,
                                        incident, .1 * incident))
        return proposal._replace(rates=rates)

    out = jax.jit(lambda state: evolving_interval_step(
        advance, state, 1800., storage, minimum_timestep=1., max_attempts=80,
        rate_template=template))(initial())
    assert out.valid and out.completed
    assert jnp.any(out.trace.used & ~out.trace.accepted)
    expected = 1e-3 * 1800. ** 2 / 2.
    np.testing.assert_allclose(out.integrated_rates.shortwave.incident, expected,
                               rtol=1e-13)
    np.testing.assert_allclose(out.integrated_rates.shortwave.reflected, .3 * expected,
                               rtol=1e-13)
    np.testing.assert_allclose(out.integrated_rates.shortwave.absorbed, .7 * expected,
                               rtol=1e-13)
    np.testing.assert_allclose(
        out.integrated_rates.shortwave.exposed_leaf_area_index, expected, rtol=1e-13)
    np.testing.assert_allclose(
        out.integrated_rates.shortwave.exposed_stem_area_index, .1 * expected, rtol=1e-13)


def test_history_template_and_output_rates_carry_shortwave_receipt():
    template = panama_replay.history_template()
    assert set(panama_replay.HISTORY_UNITS) == set(template)
    for name in ("FSDS", "FSR", "FSA"):
        assert panama_replay.HISTORY_UNITS[name] == "W/m^2"
        assert template[name] == 0.
    for name in ("ELAI", "ESAI"):
        assert panama_replay.HISTORY_UNITS[name] == "m^2/m^2"
        assert template[name] == 0.
    output = SimpleNamespace(
        land=SimpleNamespace(
            surface_latent_heat=jnp.array(12.), surface_sensible_heat=jnp.array(4.),
            water=SimpleNamespace(
                runoff=jnp.array(1e-6),
                aquifer=SimpleNamespace(baseflow=jnp.array(1e-6)))))
    shortwave = SurfaceShortwaveRecordRates(jnp.array(10.), jnp.array(4.), jnp.array(6.))
    rates = surface_flux_record_rates(output, shortwave)
    assert rates.shortwave is shortwave
    # Callers without a physical receipt still get a same-structure zero.
    zero = surface_flux_record_rates(output)
    assert isinstance(zero.shortwave, SurfaceShortwaveRecordRates)
    np.testing.assert_allclose(
        [zero.shortwave.incident, zero.shortwave.reflected, zero.shortwave.absorbed],
        [0., 0., 0.])


def test_record_rate_template_and_actual_receipt_share_one_tree():
    from gpu_ctsm.state.carbon import CohortCarbonRates

    carbon = CohortCarbonRates(jnp.zeros(2), jnp.zeros(2), jnp.zeros(2))
    state = SimpleNamespace(
        land=SimpleNamespace(soil=SimpleNamespace(liquid=jnp.zeros(4))),
        auxiliary=SimpleNamespace())
    template = vegetation_record_rate_template(state, carbon)
    output = SimpleNamespace(
        shortwave_budget=SimpleNamespace(
            optical_absorbed=jnp.array(1.), thermal_absorbed=jnp.array(1.),
            area_exchange=jnp.array(0.)),
        land=SimpleNamespace(
            surface_latent_heat=jnp.array(12.),
            surface_sensible_heat=jnp.array(4.),
            column_transpiration=jnp.array(0.),
            patch_plant_water=None,
            water=SimpleNamespace(
                runoff=jnp.array(1e-6),
                aquifer=SimpleNamespace(baseflow=jnp.array(1e-6)),
                soil=SimpleNamespace(roots=SimpleNamespace(sink=jnp.zeros(4))))))
    shortwave = SurfaceShortwaveRecordRates(jnp.array(10.), jnp.array(4.), jnp.array(6.))
    rates = vegetation_record_rates(output, carbon, shortwave_fluxes=shortwave)
    assert jax.tree.structure(rates) == jax.tree.structure(template)
    assert rates.surface_fluxes.shortwave is shortwave
    assert template.surface_fluxes.shortwave.incident.shape == ()


def test_record_rates_carry_column_heat_and_liquid_runoff():
    output = SimpleNamespace(land=SimpleNamespace(
        surface_latent_heat=jnp.array(12.),
        surface_sensible_heat=jnp.array(4.),
        canopy_sensible_heat=jnp.array(6.),
        ground_sensible_heat=jnp.array(-2.),
        water=SimpleNamespace(
            runoff=jnp.array(1e-6),
            aquifer=SimpleNamespace(baseflow=jnp.array(1e-6)),
            ice_runoff=jnp.array(9.))))
    rates = surface_flux_record_rates(output)
    np.testing.assert_array_equal(
        [rates.canopy_sensible_heat, rates.ground_sensible_heat], [6., -2.])
    np.testing.assert_allclose([rates.latent_heat, rates.sensible_heat, rates.runoff],
                               [12., 4., 2e-6])
    template = surface_flux_record_template(SimpleNamespace(gross=jnp.zeros(3)))
    assert template.latent_heat.dtype == jnp.float64
    np.testing.assert_array_equal(
        [template.latent_heat, template.sensible_heat, template.runoff], [0., 0., 0.])


def test_deferred_completion_adds_liquid_drainage_but_not_ice_export():
    surface = SurfaceFluxRecordRates(jnp.array(120.), jnp.array(60.), jnp.array(1e-3))
    water = SimpleNamespace(
        perched=SimpleNamespace(drainage=jnp.array(2e-7)),
        aquifer=SimpleNamespace(baseflow=jnp.array(3e-7)),
        ice_runoff=jnp.array(9.))
    completed = add_deferred_liquid_runoff(surface, water, jnp.array(1800.))
    np.testing.assert_allclose([completed.latent_heat, completed.sensible_heat], [120., 60.])
    np.testing.assert_allclose(completed.runoff, 1e-3 + 1800. * 5e-7)


def test_deferred_correction_reaches_nested_vegetation_rates_only():
    surface = SurfaceFluxRecordRates(jnp.array(120.), jnp.array(60.), jnp.array(1e-3))
    vegetation = VegetationRecordRates(None, None, None, surface)
    integrated = DeferredRecordRates(jnp.array(8.), jnp.array(9.), vegetation)
    water = SimpleNamespace(
        perched=SimpleNamespace(drainage=jnp.array(2e-7)),
        aquifer=SimpleNamespace(baseflow=jnp.array(3e-7)))
    completed = add_deferred_record_runoff(integrated, water, jnp.array(1800.))
    np.testing.assert_allclose(completed.runoff, 9.)
    np.testing.assert_allclose(completed.surface_runoff, 8.)
    np.testing.assert_allclose(completed.vegetation.surface_fluxes.runoff,
                               1e-3 + 1800. * 5e-7)
    np.testing.assert_allclose(completed.vegetation.surface_fluxes.latent_heat, 120.)
    # A record without optional vegetation rates is returned unchanged.
    bare = DeferredRecordRates(jnp.array(8.), jnp.array(9.))
    assert add_deferred_record_runoff(bare, water, jnp.array(1800.)) is bare


def reference(values, units, bounds):
    return ChengMonthlyHistory(np.asarray(bounds, np.float64), values, units, 0)


def test_comparison_divides_integrated_heat_and_runoff_by_month_duration():
    bounds = np.array([0., 30. * 86400., 59. * 86400.])
    values = {
        "EFLX_LH_TOT": np.array([10., -4.]),
        "FSH": np.array([2., 3.]),
        "QRUNOFF": np.array([1e-5, 2e-5]),
        "QDRAI": np.array([1e-6, 3e-6]),
        "ZWT": np.array([8.8, 6.4]),
    }
    units = {name: panama_replay.HISTORY_UNITS[name] for name in values}
    duration = np.diff(bounds)
    ledger = initialize_monthly(bounds, {name: 0. for name in values}).state._replace(
        coverage=duration,
        integrals={name: value * duration for name, value in values.items()})
    differences = compare_cheng_monthly_history(reference(values, units, bounds), ledger, units)
    for name in values:
        np.testing.assert_allclose(differences[name], 0., atol=1e-12)


def test_comparison_reports_unit_mismatch_and_missing_model_term():
    bounds = np.array([0., 30. * 86400.])
    values = {"EFLX_LH_TOT": np.array([10.]), "QRUNOFF": np.array([1e-5])}
    units = {"EFLX_LH_TOT": "W/m^2", "QRUNOFF": "mm/s"}
    duration = np.diff(bounds)
    ledger = initialize_monthly(bounds, {name: 0. for name in values}).state._replace(
        coverage=duration,
        integrals={name: value * duration for name, value in values.items()})
    with pytest.raises(ValueError, match="units and axes"):
        compare_cheng_monthly_history(
            reference(values, units, bounds), ledger,
            {**units, "EFLX_LH_TOT": "mm/s"})
    without_runoff = ledger._replace(integrals={"EFLX_LH_TOT": ledger.integrals["EFLX_LH_TOT"]})
    with pytest.raises(ValueError, match="no equivalent model monthly term.*QRUNOFF"):
        compare_cheng_monthly_history(
            reference(values, units, bounds), without_runoff, units)


def test_monthly_accumulation_splits_new_fluxes_over_accepted_substeps():
    bounds = np.array([0., 10., 20.])
    template = panama_replay.history_template()
    initial = initialize_monthly(bounds, template).state
    record = dict(template, EFLX_LH_TOT=60., FSH=30., FSH_V=35., FSH_G=-5.,
                  QRUNOFF=2e-3, QDRAI=5e-4,
                  BIOMASS_BY_PFT=jnp.array([5., 15.]))
    first = accumulate_monthly(initial, 0., 5., record, accepted=True)
    assert first.valid and first.state.coverage[0] == 5.
    second = accumulate_monthly(first.state, 5., 10., record, accepted=True)
    assert second.valid and second.state.coverage[0] == 10.
    means, complete = monthly_means(second.state)
    assert bool(complete[0]) and not bool(complete[1])
    # Two 5-s records each integrating 60 J/m2 -> 12 W/m2 over the month.
    np.testing.assert_allclose(means["EFLX_LH_TOT"][0], 12.)
    np.testing.assert_allclose(means["FSH"][0], 6.)
    np.testing.assert_array_equal([means["FSH_V"][0], means["FSH_G"][0]], [7., -1.])
    np.testing.assert_allclose(means["QRUNOFF"][0], 4e-4)
    np.testing.assert_allclose(means["QDRAI"][0], 1e-4)
    np.testing.assert_array_equal(means["BIOMASS_BY_PFT"][0], [1., 3.])
    rejected = accumulate_monthly(second.state, 10., 15., record, accepted=False)
    assert not rejected.valid
    jax.tree.map(np.testing.assert_array_equal, rejected.state, second.state)
    final = accumulate_monthly(second.state, 10., 20., record, accepted=True)
    name = "BIOMASS_BY_PFT"
    units = {name: panama_replay.HISTORY_UNITS[name]}
    expected = reference({name: np.array([[1., 3.], [.5, 1.5]])}, units, bounds)
    np.testing.assert_array_equal(
        compare_cheng_monthly_history(expected, final.state, units)[name], np.zeros((2, 2)))


def test_extended_evaluation_ledger_and_spinup_checkpoints_round_trip(tmp_path, capsys):
    cold = {"site": jnp.arange(3.), "clock": jnp.array(7, jnp.int32)}
    configuration = {"schema": "panama-history-flux-test"}
    spinup = ReplayCheckpoint(cold, None, jnp.array(0, jnp.int32))
    spinup_path = tmp_path / "spinup.npz"
    save_checkpoint(spinup_path, spinup, configuration)
    restored = panama_replay.load_replay_checkpoint(spinup_path, cold, configuration)
    assert restored.monthly is None and int(restored.records) == 0
    jax.tree.map(np.testing.assert_array_equal, restored.model, cold)

    # A legacy spin-up configuration differed only in monthly ledger units.
    # Its monthly=None tree is unaffected by the extended evaluation ledger.
    legacy_configuration = {
        **configuration, "monthly_units": {"GPP": "gC/m^2/s"}}
    current_configuration = {
        **configuration, "monthly_units": dict(panama_replay.HISTORY_UNITS),
        "member_row_sha256": "original"}
    legacy_path = tmp_path / "legacy-spinup.npz"
    save_checkpoint(legacy_path, spinup, legacy_configuration)
    restored = panama_replay.load_replay_checkpoint(
        legacy_path, cold, current_configuration)
    assert restored.monthly is None
    assert "legacy checkpoint has no parameter-row hash" in capsys.readouterr().err
    save_checkpoint(spinup_path, spinup, current_configuration)
    with pytest.raises(ValueError, match="configuration mismatch"):
        panama_replay.load_replay_checkpoint(
            spinup_path, cold, {**current_configuration, "member_row_sha256": "changed"})
    with pytest.raises(ValueError, match="configuration mismatch"):
        panama_replay.load_replay_checkpoint(
            legacy_path, cold, {**current_configuration, "schema": "other"})

    # A previous GPP-only evaluation ledger is not silently upgraded with
    # zero-filled heat/runoff months; it must be regenerated.
    legacy_fields = ("water_input", "water_loss", "energy_input", "energy_output", "GPP")
    legacy_bounds = panama_replay.evaluation_bounds()
    legacy_ledger = initialize_monthly(
        legacy_bounds, {name: 0. for name in legacy_fields}).state
    legacy_evaluation = ReplayCheckpoint(cold, legacy_ledger, jnp.array(5, jnp.int32))
    legacy_evaluation_path = tmp_path / "legacy-evaluation.npz"
    save_checkpoint(legacy_evaluation_path, legacy_evaluation, configuration)
    with pytest.raises(ValueError, match="tree mismatch"):
        panama_replay.load_replay_checkpoint(
            legacy_evaluation_path, cold, configuration)

    bounds = panama_replay.evaluation_bounds()
    ledger = initialize_monthly(bounds, panama_replay.history_template()).state
    integrals = {name: jnp.arange(1., value.size + 1).reshape(value.shape)
                 for name, value in ledger.integrals.items()}
    duration = jnp.asarray(np.diff(bounds))
    ledger = ledger._replace(integrals=integrals, coverage=duration)
    evaluation = ReplayCheckpoint(cold, ledger, jnp.array(5, jnp.int32))
    evaluation_path = tmp_path / "evaluation.npz"
    save_checkpoint(evaluation_path, evaluation, configuration)
    restored = panama_replay.load_replay_checkpoint(evaluation_path, cold, configuration)
    assert set(restored.monthly.integrals) == set(panama_replay.HISTORY_UNITS)
    jax.tree.map(np.testing.assert_array_equal, restored, evaluation)
    # The old spinup template still restores a checkpoint with no ledger.
    assert load_checkpoint(spinup_path, spinup, current_configuration).monthly is None


def test_archive_fluxes_are_accepted_and_component_fields_stay_unmatched(capsys):
    parser = panama_replay.build_parser()
    args = parser.parse_args([
        "--config", "panama.json", "--history-reference", "history.nc",
        "--history-member", "0", "--history-fields", "EFLX_LH_TOT,FSH,QRUNOFF,QDRAI,ZWT"])
    panama_replay.validate_args(parser, args)
    assert args.history_fields == ("EFLX_LH_TOT", "FSH", "QRUNOFF", "QDRAI", "ZWT")
    assert panama_replay.HISTORY_UNITS["EFLX_LH_TOT"] == "W/m^2"
    assert panama_replay.HISTORY_UNITS["FSH"] == "W/m^2"
    assert panama_replay.HISTORY_UNITS["QRUNOFF"] == "mm/s"
    assert panama_replay.HISTORY_UNITS["QDRAI"] == "mm/s"
    assert panama_replay.HISTORY_UNITS["ZWT"] == "m"

    parser = panama_replay.build_parser()
    args = parser.parse_args([
        "--config", "panama.json", "--history-reference", "history.nc",
        "--history-member", "0", "--history-fields", "QSNWCPICE"])
    with pytest.raises(SystemExit) as error:
        panama_replay.validate_args(parser, args)
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "no equivalent model monthly term" in stderr
    assert "QSNWCPICE" in stderr

    parser = panama_replay.build_parser()
    args = parser.parse_args([
        "--config", "panama.json", "--history-reference", "history.nc",
        "--history-member", "0", "--history-fields", "QRGWL"])
    with pytest.raises(SystemExit) as error:
        panama_replay.validate_args(parser, args)
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "QRGWL" in stderr and "baseflow included" in stderr


def test_biomass_by_pft_uses_count_and_site_area_with_active_masks():
    from gpu_ctsm.state.carbon import CohortCarbonPools

    mass = jnp.array([[2., 3.], [40., 50.]])
    zero = jnp.zeros_like(mass)
    carbon = CohortCarbonPools(zero[..., None], zero, zero, mass, zero, zero)
    cohorts = SimpleNamespace(
        active=jnp.array([[True, True], [True, False]]),
        number=jnp.array([[4., 2.], [8., 10.]]),
        pft=jnp.array([[1, 0], [0, 1]]), plants=SimpleNamespace(carbon=carbon),
    )
    patches = SimpleNamespace(active=jnp.array([True, False]), cohorts=cohorts)
    np.testing.assert_allclose(panama_replay.biomass_by_pft(patches, 10.), [.6, .8])
