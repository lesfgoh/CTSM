"""Cheap CLI/config checks for the standalone Panama replay example."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import panama_replay


def parse(*arguments):
    parser = panama_replay.build_parser()
    args = parser.parse_args(["--config", "panama.json", *arguments])
    return parser, args


def test_example_has_no_test_imports():
    source = Path(panama_replay.__file__).read_text()
    assert "from test_" not in source
    assert "import test_" not in source


def test_help_exits_successfully():
    with pytest.raises(SystemExit) as exc:
        panama_replay.main(["--help"])
    assert exc.value.code == 0


def test_archive_reference_requires_explicit_member_and_fields():
    parser, args = parse("--history-reference", "history.nc")
    with pytest.raises(SystemExit) as exc:
        panama_replay.validate_args(parser, args)
    assert exc.value.code == 2

    parser, args = parse("--history-reference", "history.nc",
                         "--history-member", "0")
    with pytest.raises(SystemExit) as exc:
        panama_replay.validate_args(parser, args)
    assert exc.value.code == 2

    parser, args = parse("--history-reference", "history.nc",
                         "--history-member", "0", "--history-fields", "GPP")
    panama_replay.validate_args(parser, args)
    assert args.history_fields == ("GPP",)

    parser, args = parse("--history-reference", "history.nc",
                         "--history-member", "0",
                         "--history-fields", "GPP,energy_input")
    panama_replay.validate_args(parser, args)
    assert args.history_fields == ("GPP", "energy_input")


def test_history_mapping_rejected_without_reference():
    parser, args = parse("--history-member", "0")
    with pytest.raises(SystemExit) as exc:
        panama_replay.validate_args(parser, args)
    assert exc.value.code == 2

    parser, args = parse("--history-fields", "GPP")
    with pytest.raises(SystemExit) as exc:
        panama_replay.validate_args(parser, args)
    assert exc.value.code == 2


def test_unsupported_history_field_and_bad_bounds_rejected():
    parser, args = parse("--history-reference", "history.nc",
                         "--history-member", "0", "--history-fields", "carbon")
    with pytest.raises(SystemExit) as exc:
        panama_replay.validate_args(parser, args)
    assert exc.value.code == 2

    parser, args = parse("--stop-record", "0")
    with pytest.raises(SystemExit) as exc:
        panama_replay.validate_args(parser, args)
    assert exc.value.code == 2

    parser, args = parse("--chunk-size", "0")
    with pytest.raises(SystemExit) as exc:
        panama_replay.validate_args(parser, args)
    assert exc.value.code == 2


def test_default_settings_resolve_pinned_inputs():
    parser = panama_replay.build_parser()
    args = parser.parse_args(["--config", "panama.json"])
    settings = panama_replay.make_settings(args)
    assert settings.site_area == 10000.
    assert settings.patch_capacity == 3
    assert settings.soil_groups == panama_replay.SOIL_GROUPS
    assert settings.pft_groups == panama_replay.PFT_GROUPS
    assert not settings.use_aquifer_layer
    assert Path(settings.ctsm_parameters).is_file()
    assert Path(settings.fates_parameters).is_file()

    args = parser.parse_args(["--config", "panama.json", "--no-native-treefall"])
    settings = panama_replay.make_settings(args)
    assert settings.site_area == 1.
    assert settings.patch_capacity == 1

    _, args = parse("--archive-groundwater")
    assert panama_replay.make_settings(args).use_aquifer_layer


def test_explicit_soil_and_pft_group_overrides():
    _, args = parse("--soil-groups", "1", "2", "2", "3", "3", "4", "4",
                    "5", "5", "5", "--pft-groups", "late", "early")
    settings = panama_replay.make_settings(args)
    assert settings.soil_groups == (1, 2, 2, 3, 3, 4, 4, 5, 5, 5)
    assert settings.pft_groups == ("late", "early")
    with pytest.raises(SystemExit, match="2"):
        parse("--soil-groups", *("6",) * 10)
    with pytest.raises(SystemExit, match="2"):
        parse("--pft-groups", "early", "unknown")


def test_evaluation_bounds_and_monthly_units():
    bounds = panama_replay.evaluation_bounds()
    assert bounds.shape == (169,)
    assert bounds[0] == (2129 - 2003) * 365 * 86400
    assert bounds[-1] == (2143 - 2003) * 365 * 86400
    assert np.all(np.diff(bounds) > 0.)
    # GPP stays in the archived monthly-mean units; no hidden conversion.
    assert panama_replay.HISTORY_UNITS["GPP"] == "gC/m^2/s"
    assert set(panama_replay.history_template()) == set(panama_replay.HISTORY_UNITS)
    assert len(panama_replay.BUDGET_TOLERANCES) == 4


def _inputs(policy, *, time=None, longwave=None):
    return SimpleNamespace(
        policy=SimpleNamespace(longwave=policy),
        forcing=SimpleNamespace(
            time=(np.array([1800.0, 5400.0]) if time is None else time),
            latitude=9.153, longitude=-79.8461),
        config=SimpleNamespace(
            site=SimpleNamespace(tolerance_degrees=1e-3)))


def _write_longwave(path, times, values=None):
    netcdf = pytest.importorskip("netCDF4")
    values = np.full(len(times), 400.0) if values is None else np.asarray(values)
    with netcdf.Dataset(path, "w") as dataset:
        dataset.createDimension("time", len(times))
        variable = dataset.createVariable("time", "f8", ("time",))
        variable.units = "seconds since 2003-01-01 00:00:00"
        variable.calendar = "noleap"
        variable[:] = times
        longwave = dataset.createVariable("FLDS", "f8", ("time",))
        longwave.units = "W/m2"
        longwave[:] = values
    return path


def test_longwave_cli_defaults_are_constant_compatible():
    parser, args = parse()
    assert args.longwave_file is None
    assert args.longwave_variable == "FLDS"
    assert panama_replay.load_replay_longwave(_inputs("constant"), args) == (
        None, None)

    args = SimpleNamespace(longwave_file="longwave.nc", longwave_variable="FLDS")
    with pytest.raises(SystemExit, match="requires atmosphere.longwave.policy=provided"):
        panama_replay.load_replay_longwave(_inputs("constant"), args)
    with pytest.raises(SystemExit, match="requires --longwave-file"):
        panama_replay.load_replay_longwave(
            _inputs("provided"), SimpleNamespace(longwave_file=None,
                                                longwave_variable="FLDS"))


def test_longwave_cli_uses_strict_handshake(tmp_path):
    times = np.array([1800.0, 5400.0])
    path = _write_longwave(tmp_path / "longwave.nc", times)
    args = SimpleNamespace(longwave_file=str(path), longwave_variable="FLDS")
    values, loaded_time = panama_replay.load_replay_longwave(_inputs("provided"), args)
    np.testing.assert_array_equal(values, 400.0)
    np.testing.assert_array_equal(loaded_time, times)

    shifted = _write_longwave(tmp_path / "shifted.nc", times + 3600.0)
    with pytest.raises(SystemExit, match="does not align"):
        panama_replay.load_replay_longwave(
            _inputs("provided"), SimpleNamespace(longwave_file=str(shifted),
                                                 longwave_variable="FLDS"))


@dataclass
class _Settings:
    decomposition_layers: int = 10


def test_provided_longwave_checkpoint_identity_is_hash_scoped(tmp_path):
    prepared = SimpleNamespace(
        manifest={"provided_longwave_sha256": "first"},
        fields=SimpleNamespace(longwave=np.zeros(2)))
    args = SimpleNamespace(longwave_file=str(tmp_path / "longwave.nc"),
                           longwave_variable="FLDS")
    inputs = SimpleNamespace(policy=SimpleNamespace(longwave="provided"))
    entry = panama_replay.provided_longwave_configuration(inputs, args, prepared)
    assert entry["sha256"] == "first"
    assert entry["records"] == 2
    assert entry["file"] == str((tmp_path / "longwave.nc").resolve())

    changed = SimpleNamespace(
        manifest={"provided_longwave_sha256": "second"},
        fields=prepared.fields)
    assert panama_replay.provided_longwave_configuration(
        inputs, args, changed)["sha256"] == "second"

    constant = SimpleNamespace(policy=SimpleNamespace(longwave="constant"))
    assert panama_replay.provided_longwave_configuration(
        constant, args, prepared) is None


def test_checkpoint_configuration_omits_longwave_key_for_constant(tmp_path):
    config = SimpleNamespace(to_mapping=lambda: {"version": 1})
    cold = SimpleNamespace(manifest={"reconstructed_initialization": {
        "ctsm_sha256": "ctsm", "fates_sha256": "fates"}})
    args = SimpleNamespace(
        coupler="lilac", native_treefall=True, history_reference=None,
        history_member=None, history_fields=None, longwave_file=None,
        longwave_variable="FLDS")
    prepared = SimpleNamespace(
        manifest={"provided_longwave_sha256": "digest"},
        fields=SimpleNamespace(longwave=np.zeros(2)))

    inputs = SimpleNamespace(config=config,
                             policy=SimpleNamespace(longwave="constant"),
                             parameters=SimpleNamespace(as_dict=lambda: {"ksat1": .01}))
    built = panama_replay.checkpoint_configuration(
        inputs, _Settings(), args, cold, prepared)
    assert "provided_longwave" not in built
    assert "soil_heat_phase" not in built
    args.source_ordered_soil = True
    source_ordered = panama_replay.checkpoint_configuration(
        inputs, _Settings(), args, cold, prepared)
    assert source_ordered == {**built, "soil_heat_phase": "source_ordered"}

    inputs.policy.longwave = "provided"
    args.longwave_file = str(tmp_path / "longwave.nc")
    built = panama_replay.checkpoint_configuration(
        inputs, _Settings(), args, cold, prepared)
    assert built["provided_longwave"]["sha256"] == "digest"
    assert len(built["member_row_sha256"]) == 64
    inputs.parameters = SimpleNamespace(as_dict=lambda: {"ksat1": .02})
    changed = panama_replay.checkpoint_configuration(
        inputs, _Settings(), args, cold, prepared)
    assert changed["member_row_sha256"] != built["member_row_sha256"]


def test_rejected_physical_record_reports_only_used_attempts(capsys):
    from types import SimpleNamespace

    trace = SimpleNamespace(
        used=np.array([True, False]),
        elapsed=np.array([0., 0.]),
        timestep=np.array([30., 0.]),
        proposal_valid=np.array([False, False]),
        accepted=np.array([False, False]),
        event=np.array([0, 0]),
    )
    state = SimpleNamespace(records=2550)
    advance = panama_replay.advance_record(
        lambda *_: (state, False, np.array([False]), np.zeros(4), trace))
    proposed, accepted = advance(state, None)
    assert proposed is state
    assert not accepted
    error = capsys.readouterr().err
    assert "record 2551 rejected" in error
    assert "failed_gates=['physical_interval']" in error
    assert "'nitrogen_g_m2': 0.0" in error
    assert "[(0.0, 30.0, False, False, 0)]" in error


def test_accepted_record_reports_retried_timesteps(capsys):
    from types import SimpleNamespace

    state = SimpleNamespace(records=2550)
    trace = SimpleNamespace(
        used=np.array([True, True, True, False]),
        accepted=np.array([False, True, True, False]),
        timestep=np.array([1800., 900., 900., 0.]),
    )
    advance = panama_replay.advance_record(
        lambda *_: (state, True, np.array([True]), np.zeros(4), trace))
    assert advance(state, None) == (state, True)
    assert "record 2551 accepted after physical retry; rejected timesteps (s): [1800.0]" in (
        capsys.readouterr().err)
