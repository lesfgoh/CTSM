"""Checks for the versioned Cheng historical-replay input configuration."""
import json
import os
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import pytest

from gpu_ctsm.driver.cheng_config import (
    CONFIG_VERSION,
    ChengConfigError,
    build_replay_inputs,
    config_from_mapping,
    load_config,
    resolve_forcing_paths,
)
from gpu_ctsm.driver.spinup import cheng_cycles


REFERENCE = Path(__file__).resolve().parents[1] / "data" / "reference"
FORCING = REFERENCE / "Climate_Forcing"
SURFACE = REFERENCE / "SurfaceData_1x1_Panama_input_ELMFATES.c210101.nc"
DOMAIN = REFERENCE / "domain_1x1_Panama_ELM_c200422.nc"
PARAMETERS = REFERENCE / "Parameters_1000simulations_38parameter_values_corrected_header.csv"


def _mapping(*, member_index=0, forcing_files=("2003-01.nc",), site_latitude=9.153,
             site_longitude=-79.8461, site_tolerance=1e-3, longwave=None,
             resampling=None, cold_start=None):
    paths = {
        "forcing_directory": str(FORCING),
        "surface": str(SURFACE),
        "domain": str(DOMAIN),
        "parameters": str(PARAMETERS),
    }
    if forcing_files is not None:
        paths["forcing_files"] = list(forcing_files)
    return {
        "version": CONFIG_VERSION,
        "member_index": member_index,
        "paths": paths,
        "site": {
            "latitude": site_latitude,
            "longitude": site_longitude,
            "tolerance_degrees": site_tolerance,
        },
        "atmosphere": {
            "clock_basis": "UTC",
            "utc_offset_hours": 0.0,
            "solar_geometry": "circular_365",
            "visible_fraction": 0.5,
            "diffuse_fraction": 0.5,
            "longwave": longwave or {"policy": "constant", "constant_wm2": 400.0},
            "co2_ppm": 400.0,
            "night_shortwave": "zero",
        },
        "resampling": resampling or {"step_seconds": 1800, "state_method": "hold"},
        "cold_start": cold_start or {
            "state_archived": False,
            "source": "pinned CTSM/FATES source revision recorded in docs/implementation_plan.md",
            "assumptions": [
                "Cold-start components are reconstructed from the pinned source as they are ported.",
                "Monthly mean history is never used as an initial condition.",
            ],
        },
        "provisional": {
            "clock_basis": "UTC is selected explicitly; the archive has no clock attribute.",
            "longwave": "Constant longwave is an explicit demonstrator, not inferred meteorology.",
            "member_mapping": "The zero-based CSV row is positional; history identity is unconfirmed.",
        },
    }


def _write(tmp_path, mapping, name="cheng.json"):
    path = tmp_path / name
    path.write_text(json.dumps(mapping))
    return path


def test_actual_panama_configuration_and_inputs(tmp_path):
    config = load_config(_write(tmp_path, _mapping()))
    assert config.version == CONFIG_VERSION
    assert config.member_index == 0
    assert config.forcing_directory == FORCING.resolve()
    assert config_from_mapping(config.to_mapping()) == config
    json.dumps(config.to_mapping(), allow_nan=False)

    inputs = build_replay_inputs(config)

    # Coordinates from the real surface/domain and forcing archive are resolved
    # and checked against the explicitly configured site.
    assert inputs.static.latitude == pytest.approx(9.153)
    assert inputs.static.longitude == pytest.approx(-79.8461)
    assert inputs.forcing.latitude == pytest.approx(9.153)
    assert inputs.forcing.longitude == pytest.approx(-79.8461)
    assert inputs.manifest["site"]["verified"] is True

    # One actual monthly file (January 2003) is subdivided explicitly.
    assert len(inputs.forcing.time) == 744 * 2
    assert np.all(np.diff(inputs.forcing.time) == 1800.0)

    assert inputs.forcing.metadata["record_seconds"] == 1800
    assert inputs.forcing.metadata["state_interpolation"] == "hold"

    # Zero-based positional row selection is separate from history/CTSM mapping.
    table = inputs.parameter_table
    assert table.values.shape == (1000, 38)
    assert np.array_equal(inputs.parameters.values, table.values[0])
    assert not np.array_equal(inputs.parameters.values, table.values[1])
    assert inputs.parameters.member_index == 0
    assert inputs.parameters.selection_basis.startswith("positional zero-based")
    assert "unconfirmed" in inputs.parameters.history_mapping
    assert "unresolved" in inputs.parameters.ctsm_mapping
    assert set(inputs.parameters.unresolved_columns) == {
        "fmax_or_slope_col21", "fmax_or_slope_col24"}
    assert inputs.manifest["parameter_selection"]["values"]["ksat1"] == pytest.approx(
        float(table.values[0, 0]))

    assert inputs.cycles == ()
    assert inputs.cycle_bounds() == ()

    # No cold-start state is supplied or fabricated.
    assert inputs.manifest["cold_start"]["state_supplied"] is False
    assert inputs.manifest["cold_start"]["state_archived"] is False
    assert inputs.manifest["historical_replay"] is False
    assert inputs.manifest["configuration_only"] is True
    assert inputs.manifest["unresolved"]["fmax_slope_columns"] == [
        "fmax_or_slope_col21", "fmax_or_slope_col24"]
    json.dumps(inputs.manifest, allow_nan=False)

    # The existing atmospheric adapter consumes the returned inputs unchanged.
    prepared = inputs.prepare()
    assert np.all(np.asarray(prepared.fields.valid))
    assert np.allclose(np.asarray(prepared.fields.longwave), 400.0)
    assert prepared.manifest["historical_replay"] is False
    assert prepared.manifest["policy"]["clock_basis"] == "UTC"
    assert prepared.manifest["policy"]["co2_ppm"] == 400.0


def test_full_archive_resolution_uses_schedule_bounds(tmp_path):
    config = load_config(_write(tmp_path, _mapping(forcing_files=None)))
    paths = resolve_forcing_paths(config)
    assert len(paths) == 168
    assert paths[0].name == "2003-01.nc"
    assert paths[-1].name == "2016-12.nc"
    assert sum(path.name.startswith("2016-") for path in paths) == 12

    # Load the complete actual archive and exercise coverage validation. The
    # confirmed 14-year no-leap cycle has 122,640 hourly records.
    inputs = build_replay_inputs(config)
    # The existing confirmed schedule is reused unchanged.
    assert inputs.cycles == cheng_cycles()
    assert len(inputs.cycles) == 10
    assert [cycle.phase for cycle in inputs.cycles[:9]] == ["spinup"] * 9
    assert inputs.cycles[-1].phase == "evaluation"
    assert inputs.cycle_bounds()[0] == (0.0, 14.0 * 365.0 * 86400.0)
    assert inputs.cycle_bounds()[-1] == (9.0 * 14.0 * 365.0 * 86400.0,
                                        10.0 * 14.0 * 365.0 * 86400.0)

    assert inputs.manifest["forcing"]["complete_archive"] is True
    assert inputs.manifest["forcing"]["records"] == 14 * 365 * 24
    assert inputs.forcing.latitude == pytest.approx(9.153)
    assert inputs.forcing.longitude == pytest.approx(-79.8461)
    assert len(inputs.forcing.time) == 2 * 14 * 365 * 24
    assert np.all(np.diff(inputs.forcing.time) == 1800.0)

    mapping = config.to_mapping()
    mapping["resampling"]["state_method"] = "archive_lag"
    lagged_config = config_from_mapping(mapping)
    assert config_from_mapping(lagged_config.to_mapping()) == lagged_config
    lagged = build_replay_inputs(lagged_config)
    np.testing.assert_array_equal(lagged.forcing.time, inputs.forcing.time)
    for field in ("temperature", "shortwave", "precipitation"):
        np.testing.assert_array_equal(lagged.forcing.fields[field],
                                      np.roll(inputs.forcing.fields[field], 1))
    assert not np.array_equal(lagged.forcing.fields["specific_humidity"],
                              np.roll(inputs.forcing.fields["specific_humidity"], 1))
    assert np.all(lagged.prepare().fields.valid)


def test_east_positive_longitude_is_resolved(tmp_path):
    # The forcing/domain files use 280.1539 degrees east; the readers normalize
    # it to -79.8461, and the configuration site must resolve to the same value.
    config = load_config(_write(tmp_path, _mapping(site_longitude=280.1539)))
    assert config.site.longitude == pytest.approx(-79.8461)
    inputs = build_replay_inputs(config)
    assert inputs.manifest["site"]["verified"] is True


def test_relative_paths_resolve_against_config_directory(tmp_path):
    mapping = _mapping()
    mapping["paths"] = {
        "forcing_directory": os.path.relpath(FORCING, tmp_path),
        "surface": os.path.relpath(SURFACE, tmp_path),
        "domain": os.path.relpath(DOMAIN, tmp_path),
        "parameters": os.path.relpath(PARAMETERS, tmp_path),
        "forcing_files": ["2003-01.nc"],
    }
    config = load_config(_write(tmp_path, mapping))
    assert config.forcing_directory == FORCING.resolve()
    assert config.surface_path == SURFACE.resolve()
    assert config.domain_path == DOMAIN.resolve()
    assert config.parameter_path == PARAMETERS.resolve()


def test_missing_config_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="configuration file not found"):
        load_config(tmp_path / "absent.json")


@pytest.mark.parametrize("missing", ["version", "member_index", "paths", "site",
                                     "atmosphere", "resampling", "cold_start",
                                     "provisional"])
def test_missing_required_configuration_key(tmp_path, missing):
    mapping = _mapping()
    del mapping[missing]
    with pytest.raises(ChengConfigError, match=missing):
        load_config(_write(tmp_path, mapping))


def test_wrong_configuration_version(tmp_path):
    mapping = _mapping()
    mapping["version"] = CONFIG_VERSION + 1
    with pytest.raises(ChengConfigError, match="unsupported configuration version"):
        config_from_mapping(mapping)


def test_negative_member_index_rejected_at_load(tmp_path):
    with pytest.raises(ChengConfigError, match="member_index"):
        load_config(_write(tmp_path, _mapping(member_index=-1)))


def test_member_index_out_of_range_rejected_against_archive(tmp_path):
    config = load_config(_write(tmp_path, _mapping(member_index=1000)))
    with pytest.raises(ChengConfigError, match="out of range"):
        build_replay_inputs(config)


def test_site_mismatch_rejected_against_panama_inputs(tmp_path):
    # Still a valid coordinate, but not the archived BCI site.
    config = load_config(_write(tmp_path, _mapping(site_latitude=9.2,
                                                   site_tolerance=1e-3)))
    with pytest.raises(ChengConfigError, match="do not match configured site"):
        build_replay_inputs(config)


def test_invalid_site_coordinate_rejected_at_load(tmp_path):
    with pytest.raises(ChengConfigError, match="site.latitude"):
        load_config(_write(tmp_path, _mapping(site_latitude=100.0)))


def test_cold_start_requirements_are_explicit(tmp_path):
    mapping = _mapping()
    mapping["cold_start"]["assumptions"] = []
    with pytest.raises(ChengConfigError, match="assumptions"):
        config_from_mapping(mapping)

    mapping = _mapping()
    mapping["cold_start"]["state_archived"] = True
    with pytest.raises(ChengConfigError, match="archived cold-start state"):
        config_from_mapping(mapping)

    mapping = _mapping()
    del mapping["cold_start"]["source"]
    with pytest.raises(ChengConfigError, match="source"):
        config_from_mapping(mapping)


def test_provided_longwave_is_never_inferred(tmp_path):
    config = load_config(_write(tmp_path, _mapping(
        longwave={"policy": "provided"})))
    assert config_from_mapping(config.to_mapping()) == config
    inputs = build_replay_inputs(config)
    with pytest.raises(ChengConfigError, match="longwave"):
        inputs.prepare()

    supplied = np.full(len(inputs.forcing.time), 410.0)
    time = inputs.forcing.time
    with pytest.raises(ChengConfigError, match="align"):
        inputs.prepare(longwave=supplied, longwave_time=time + 1)
    with pytest.raises(ChengConfigError, match="nonnegative"):
        inputs.prepare(longwave=-supplied, longwave_time=time)
    prepared = inputs.prepare(longwave=supplied, longwave_time=time)
    assert np.allclose(np.asarray(prepared.fields.longwave), 410.0)
    changed = inputs.prepare(longwave=supplied + 1, longwave_time=time)
    assert prepared.manifest["provided_longwave_sha256"] != changed.manifest[
        "provided_longwave_sha256"]
    json.dumps(prepared.manifest, allow_nan=False)


def test_resampling_settings_are_required_and_validated(tmp_path):
    mapping = _mapping()
    del mapping["resampling"]["state_method"]
    with pytest.raises(ChengConfigError, match="state_method"):
        config_from_mapping(mapping)

    mapping = _mapping(resampling={"step_seconds": 7, "state_method": "hold"})
    with pytest.raises(ChengConfigError, match="divisor of 3600"):
        config_from_mapping(mapping)


def test_atmospheric_policy_is_validated_by_existing_adapter():
    mapping = _mapping()
    mapping["atmosphere"]["clock_basis"] = "UTC"
    mapping["atmosphere"]["utc_offset_hours"] = 1.0
    with pytest.raises(ChengConfigError, match="zero offset"):
        config_from_mapping(mapping)

    mapping = _mapping()
    mapping["atmosphere"]["longwave"] = {"policy": "constant"}
    with pytest.raises(ChengConfigError, match="constant_wm2"):
        config_from_mapping(mapping)


def test_bind_real_member_to_explicit_soil_and_pft_groups(tmp_path):
    from gpu_ctsm.driver.cheng_parameters import bind_cheng_member

    inputs = build_replay_inputs(load_config(_write(tmp_path, _mapping())))
    row = inputs.parameters
    choices = dict(soil_groups=[1, 2, 5, 5], pft_groups=["late", "early", "late"])
    bound = bind_cheng_member(row, **choices, fmax_column=21)
    raw = row.as_dict()
    np.testing.assert_array_equal(bound.hydraulics.porosity,
        [raw[k] for k in ("watsat1", "watsat2", "watsat5", "watsat5")])
    np.testing.assert_array_equal(bound.vcmax25,
        [raw[k] for k in ("vcmax_late", "vcmax_early", "vcmax_late")])
    np.testing.assert_array_equal(bound.leaf_root_lifetime_years,
        [raw[k] for k in ("turnover_late", "turnover_early", "turnover_late")])
    alternate = bind_cheng_member(row, **choices, fmax_column=24)
    assert (bound.fmax, bound.slope) == (alternate.slope, alternate.fmax)
    roots = bound.root_fractions(np.array([0., .1, .4, .9, 1.3]), active_layers=3)
    np.testing.assert_allclose(roots.sum(axis=-1), 1.)
    np.testing.assert_array_equal(roots[:, -1], 0.)
    with pytest.raises(ValueError, match="21 or 24"):
        bind_cheng_member(row, **choices, fmax_column=22)


def test_real_forcing_chunks_preserve_model_clock_across_spinup(tmp_path):
    from gpu_ctsm.driver.cheng_records import cheng_record_chunk, iter_cheng_record_chunks

    inputs = build_replay_inputs(load_config(_write(tmp_path, _mapping(forcing_files=None))))
    prepared = inputs.prepare()
    cycle = len(inputs.forcing.time)
    first = 9 * cycle - 1
    records = cheng_record_chunk(inputs, prepared, first, 2, coupler="lilac")
    dt = 1800
    np.testing.assert_array_equal(records.start, [dt * first, dt * (first + 1)])
    np.testing.assert_array_equal(records.payload.model_year, [2128, 2129])
    np.testing.assert_array_equal(records.payload.day_of_year, [365, 1])
    np.testing.assert_array_equal(records.payload.time_of_day, [0, dt])
    np.testing.assert_array_equal(records.payload.forcing.time, [inputs.forcing.time[-1], 900.])
    assert records.payload.next_forcing.time[0] == 900.
    chunks = list(iter_cheng_record_chunks(inputs, prepared, first, first + 3,
                                           chunk_size=2, coupler="lilac"))
    np.testing.assert_array_equal(chunks[0].payload.model_year, [2128, 2129])
    np.testing.assert_array_equal(chunks[1].start, [dt * (first + 2)])
    assert chunks[0].payload.next_forcing.time[-1] == chunks[1].payload.forcing.time[0]
    with pytest.raises(ValueError, match="exceeds"):
        cheng_record_chunk(inputs, prepared, 10 * cycle, 1, coupler="lilac")

    diagnostic = build_replay_inputs(load_config(_write(tmp_path, _mapping())))
    prepared = diagnostic.prepare()
    month = len(diagnostic.forcing.time)
    first_two = cheng_record_chunk(diagnostic, prepared, 0, 2, coupler="lilac")
    assert first_two.start[0] == 0
    np.testing.assert_array_equal(first_two.payload.doalb, [False, True])
    nuopc = cheng_record_chunk(diagnostic, prepared, 0, 2, coupler="nuopc",
        nextsw_cday=np.array([1.125, -1.]), caldayp1=np.array([1.125, 1.25]))
    np.testing.assert_array_equal(nuopc.payload.doalb, [True, False])
    with pytest.raises(ValueError, match="coupler calendar"):
        cheng_record_chunk(diagnostic, prepared, 0, 1, coupler="nuopc")
    with pytest.raises(ValueError, match="look-ahead"):
        cheng_record_chunk(diagnostic, prepared, month - 1, 1, coupler="lilac")
    january = 31 * 48
    diagnostic = build_replay_inputs(load_config(_write(tmp_path,
        _mapping(forcing_files=("2003-01.nc", "2003-02.nc")))))
    last, = iter_cheng_record_chunks(diagnostic, diagnostic.prepare(),
        january - 48, january, chunk_size=48, coupler="lilac")
    assert last.stop[-1] == 31 * 86400
    assert last.payload.next_forcing.time[-1] == 31 * 86400 + dt / 2


def test_panama_surface_texture_uses_native_thermal_grid(tmp_path):
    from netCDF4 import Dataset
    from gpu_ctsm.driver.cheng_soil_grid import cheng_soil_column

    inputs = build_replay_inputs(load_config(_write(tmp_path, _mapping())))
    site = inputs.static
    column = cheng_soil_column(site, hydrologic_layers=10)
    assert column.valid
    history = REFERENCE / "Cheng_etal_ELMFATES_1000ensm_clm2h0.nc"
    with Dataset(history) as dataset:
        np.testing.assert_allclose(column.grid.centers, dataset["levgrnd"][:], rtol=1e-7)
    np.testing.assert_array_equal(column.sand_percent[:10], site.soil["PCT_SAND"])
    np.testing.assert_array_equal(column.clay_percent[10:], site.soil["PCT_CLAY"][-1])
    np.testing.assert_array_equal(column.organic_density[:10], site.soil["ORGANIC"])
    np.testing.assert_array_equal(column.organic_density[10:], 0.)

    from gpu_ctsm.driver.cheng_soil_grid import SoilTextureConstants, cheng_soil_thermal

    constants = SoilTextureConstants(8.8, 2.9, .05, .25, 2700., 2.1, 2.2, 2.5, 130., 1.)
    porosity = np.full(15, .45)
    thermal = cheng_soil_thermal(column, porosity, constants, organic_fraction_squared=False)
    sand, clay, organic = (site.soil[name][0] for name in ("PCT_SAND", "PCT_CLAY", "ORGANIC"))
    fraction = organic / 130.
    expected_heat = 1.e6 * ((1. - fraction) * (2.1 * sand + 2.2 * clay) / (sand + clay) + 2.5 * fraction)
    expected_solid = (1. - fraction) * (8.8 * sand + 2.9 * clay) / (sand + clay) + .25 * fraction
    mineral_density = (1. - (.489 - .00126 * sand)) * 2700.
    expected_dry = (1. - fraction) * (.135 * mineral_density + 64.7) / (
        2700. - .947 * mineral_density) + .05 * fraction
    np.testing.assert_allclose([thermal.solid_heat_capacity[0],
        thermal.mineral_conductivity_factor[0], thermal.dry_conductivity[0]],
        [expected_heat, expected_solid**.55, expected_dry], rtol=1e-14)


def test_member_overrides_pinned_fates_sla_and_wood_density(tmp_path):
    from gpu_ctsm.driver.cheng_fates_traits import read_fates_cold_traits
    from gpu_ctsm.driver.cheng_parameters import bind_cheng_member

    inputs = build_replay_inputs(load_config(_write(tmp_path, _mapping())))
    member = bind_cheng_member(inputs.parameters, soil_groups=[1, 2, 3, 4, 5],
        pft_groups=["early", "late"], fmax_column=21)
    path = REFERENCE.parents[2] / "src/fates/parameter_files/fates_params_default.json"
    tropical = "broadleaf_evergreen_tropical_tree"
    traits = read_fates_cold_traits(path, [tropical, tropical], member=member)
    np.testing.assert_array_equal(traits.allometry.leaf.wood_density, member.wood_density)
    np.testing.assert_array_equal(traits.allometry.leaf.specific_leaf_area, member.specific_leaf_area)
    np.testing.assert_array_equal(traits.turnover.root_lifetime, member.leaf_root_lifetime_years)
    np.testing.assert_array_equal(traits.turnover.leaf_lifetime[:, 0], member.leaf_root_lifetime_years)
    np.testing.assert_array_equal(traits.turnover.understory_leaf_lifetime, traits.turnover.leaf_lifetime)
    np.testing.assert_array_equal(traits.mortality.background, member.background_mortality)
    np.testing.assert_array_equal(traits.reproduction.seed_allocation, [.1, .1])
    np.testing.assert_array_equal(traits.reproduction.diameter_threshold, [90., 90.])


def test_pinned_ctsm_defaults_supply_panama_soil_initializers(tmp_path):
    from gpu_ctsm.driver.cheng_cold_biogeochemistry import cold_start_biogeochemistry
    from gpu_ctsm.driver.cheng_ctsm_traits import read_ctsm_cold_traits
    from gpu_ctsm.driver.cheng_soil_grid import cheng_soil_column, cheng_soil_thermal

    path = REFERENCE / "ctsm_defaults/ctsm60_params.c260518.nc"
    if not path.is_file():
        pytest.skip("pinned CTSM inputdata file unavailable")
    traits = read_ctsm_cold_traits(path)
    assert traits.source_sha256 == "139294edfc590456831f28dea1e51b3c1c6d716f66b42ed1883750dcd0a8d62e"
    np.testing.assert_array_equal(traits.carbon_stock, [0., 0., 0., 200., 200., 200.])
    np.testing.assert_array_equal(traits.cn_ratio, [90., 90., 90., 8., 11., 11.])
    inputs = build_replay_inputs(load_config(_write(tmp_path, _mapping())))
    column = cheng_soil_column(inputs.static, hydrologic_layers=10)
    thermal = cheng_soil_thermal(column, np.full(15, .45), traits.texture,
        organic_fraction_squared=False)
    assert np.all(np.isfinite(thermal))
    cold = cold_start_biogeochemistry(column.grid.centers[:10], traits.carbon_stock,
        traits.cn_ratio, traits.stock_depth, decomposition_layers=10, physical_layers=15)
    expected = np.where((np.asarray(column.grid.centers[:10]) < 1.5)[:, None],
        traits.carbon_stock, 0.)
    np.testing.assert_array_equal(cold.soil.pools.carbon, expected)

    from gpu_ctsm.driver.cheng_cold_column import build_cheng_cold_column
    from gpu_ctsm.driver.cheng_parameters import bind_cheng_member

    member = bind_cheng_member(inputs.parameters,
        soil_groups=[1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        pft_groups=["early", "late"], fmax_column=21)
    state = build_cheng_cold_column(inputs.static, member, traits, bedrock_layer=10,
        decomposition_layers=10, cohort_capacity=6, aquifer_temperature=274.,
        organic_fraction_squared=False)
    np.testing.assert_array_equal(state.land.land.soil.temperature, 272.)
    expected_ice = .75 * 917. * column.grid.thickness[:10] * member.hydraulics.porosity
    np.testing.assert_allclose(state.land.land.soil.ice[:10], expected_ice)
    np.testing.assert_array_equal(state.land.land.soil.ice[10:], 0.)
    assert state.biogeochemistry.gas.gas.oxygen.unsaturated_stress.shape == (10,)
    aquifer_state = build_cheng_cold_column(inputs.static, member, traits,
        bedrock_layer=10, decomposition_layers=10, cohort_capacity=6,
        aquifer_temperature=274., organic_fraction_squared=False,
        use_aquifer_layer=True)
    np.testing.assert_allclose(aquifer_state.land.land.aquifer.water, 4000.)
    np.testing.assert_allclose(aquifer_state.land.land.aquifer.water_table_depth,
                               column.grid.interfaces[10] + 5.)
    np.testing.assert_array_equal(aquifer_state.land.land.soil.ice,
                                  state.land.land.soil.ice)
    lateral, perched = traits.drainage.bind(bedrock_layer=10,
        slope_degrees=inputs.static.topography["SLOPE"])
    assert lateral.slope_degrees == perched.slope_degrees
    assert lateral.minimum_specific_yield == perched.minimum_specific_yield == .02
    reactions = traits.reactions.bind(column.sand_percent[:10])
    np.testing.assert_array_equal(reactions.som_cn_ratio, [8., 11., 11.])
    assert reactions.lifetime_years[1] == reactions.lifetime_years[2]
    assert traits.organic_mixing.diffusivity == pytest.approx(3.1709791983764588e-12, abs=1e-20)
    assert traits.soluble_nitrate_fraction == 1.
    methane = traits.methane
    assert methane.zone.production.reference_temperature == 295.
    assert methane.zone.redox_timescale == 0.
    assert methane.surface_redox_timescale == 30. * 86400.
    forcing = inputs.prepare().fields
    concentration = methane.atmosphere(forcing)
    np.testing.assert_allclose(concentration[0, 0], 1.7e-6 * forcing.pressure[0]
        / (8.314462618 * forcing.temperature[0]), rtol=1e-14)
    from gpu_ctsm.biogeochem.decomposition import century_cascade
    assert century_cascade(reactions.sand_percent, reactions.respiration_fractions).valid
    assert lateral.baseflow_exponent == 1.
    assert perched.baseflow_scalar == 1.e-5
    assert state.land.land.aquifer.water == 5000.
    assert state.land.land.aquifer.water_table_depth == column.grid.interfaces[10]
    np.testing.assert_array_equal(state.biogeochemistry.soil.pools.carbon, expected)


    from gpu_ctsm.driver.cheng_soil_reactions import cheng_soil_reactions
    from gpu_ctsm.driver.soil_reactions import soil_reaction_sources

    boundary = cheng_soil_reactions(state, member, traits, carbon_litter=np.zeros((3, 10)),
        nitrogen_litter=np.zeros((3, 10)), ammonium_import=np.zeros(10),
        nitrate_import=np.zeros(10))
    np.testing.assert_array_equal(boundary.forcing.soil.potential, -15.)
    np.testing.assert_array_equal(boundary.forcing.soil.liquid, 0.)
    np.testing.assert_allclose(boundary.forcing.soil.field_capacity**(
        2. * member.hydraulics.exponent + 3.),
        member.hydraulics.porosity**(2. * member.hydraulics.exponent + 3.)
        * .1 / (86400. * member.hydraulics.saturated_conductivity))
    proposal = soil_reaction_sources(state.biogeochemistry.soil.pools,
        boundary.forcing, boundary.parameters, 1800., supplemental_nitrogen=True)
    assert proposal.reaction_valid


def test_panama_methane_site_uses_surface_area_and_verified_esmf_weights(tmp_path):
    from gpu_ctsm.driver.cheng_methane_site import read_cheng_methane_site

    defaults = REFERENCE / "ctsm_defaults"
    params = defaults / "finundated_inversiondata_0.9x1.25_c170706.nc"
    mesh = defaults / "finundated_inversiondata_0.9x1_ESMFmesh_cdf5_130621.nc"
    weights = REFERENCE.parent / "generated/methane_tws/weights.nc"
    if not all(path.is_file() for path in (params, mesh, weights)):
        pytest.skip("pinned methane mapping inputs unavailable")
    inputs = build_replay_inputs(load_config(_write(tmp_path, _mapping())))
    site = read_cheng_methane_site(inputs, params, mesh, weights)
    assert site.grid_area_km2 == pytest.approx(57930.44261874)
    assert site.latitude == inputs.forcing.latitude
    assert site.tws.slope == pytest.approx(-2.328450276576216e-5)
    assert site.tws.intercept == pytest.approx(.1476643032822376)

    from gpu_ctsm.driver.cheng_cold_column import build_cheng_cold_column
    from gpu_ctsm.driver.cheng_ctsm_traits import read_ctsm_cold_traits
    from gpu_ctsm.driver.cheng_parameters import bind_cheng_member
    from gpu_ctsm.driver.cheng_soil_methane import cheng_soil_methane_inputs
    from gpu_ctsm.driver.cheng_soil_reactions import cheng_soil_reactions

    default_path = defaults / "ctsm60_params.c260518.nc"
    if not default_path.is_file():
        pytest.skip("pinned CTSM inputdata file unavailable")
    ctsm = read_ctsm_cold_traits(default_path)
    member = bind_cheng_member(inputs.parameters,
        soil_groups=[1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        pft_groups=["early", "late"], fmax_column=21)
    column = build_cheng_cold_column(inputs.static, member, ctsm, bedrock_layer=10,
        decomposition_layers=10, cohort_capacity=6, aquifer_temperature=274.,
        organic_fraction_squared=False)
    reaction = cheng_soil_reactions(column, member, ctsm, carbon_litter=np.zeros((3, 10)),
        nitrogen_litter=np.zeros((3, 10)), ammonium_import=np.zeros(10),
        nitrate_import=np.zeros(10))
    record = jax.tree.map(lambda x: x[0], inputs.prepare().fields)
    boundary = cheng_soil_methane_inputs(column, member, ctsm, reaction, site, record,
        ground_conductance=.005, microtopography_sigma=.05, surface_fraction=0.,
        active_layer=0., previous_active_layer=0., bedrock_layer=10)
    assert boundary.gas_forcing.soil.temperature.shape == (10,)
    assert boundary.water_stores.soil_liquid.shape == (1, 15)
    assert boundary.gas_parameters.production.reference_temperature == 295.
    assert boundary.gas_forcing.atmosphere[0] > 0.


def test_clm4_shortwave_partition_round_trips_without_fixed_diffuse():
    mapping = _mapping()
    baseline = config_from_mapping(mapping).to_mapping()
    assert "shortwave_partition" not in baseline["atmosphere"]

    atmosphere = mapping["atmosphere"]
    atmosphere["shortwave_partition"] = "clm4_offline"
    with pytest.raises(ChengConfigError, match="no diffuse_fraction"):
        config_from_mapping(mapping)
    del atmosphere["diffuse_fraction"]
    selected = config_from_mapping(mapping)
    assert selected.policy().shortwave_partition == "clm4_offline"
    assert config_from_mapping(selected.to_mapping()) == selected
    assert "diffuse_fraction" not in selected.to_mapping()["atmosphere"]
