"""Cheap CLI/config checks for the standalone Panama replay example."""
from pathlib import Path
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
    assert Path(settings.ctsm_parameters).is_file()
    assert Path(settings.fates_parameters).is_file()

    args = parser.parse_args(["--config", "panama.json", "--no-native-treefall"])
    settings = panama_replay.make_settings(args)
    assert settings.site_area == 1.
    assert settings.patch_capacity == 1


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
    assert "[(0.0, 30.0, False, False, 0)]" in error
