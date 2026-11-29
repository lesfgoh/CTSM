"""Strict provided-longwave file-contract checks."""
from pathlib import Path

import numpy as np
import pytest

netcdf = pytest.importorskip("netCDF4")

from gpu_ctsm.io.longwave import load_longwave


REFERENCE_UNITS = "seconds since 2003-01-01 00:00:00"


def write_longwave(path, *, records=4, units="W/m2", calendar="noleap",
                   start=1800.0, step=3600.0, values=None, extra_dim=None):
    with netcdf.Dataset(path, "w") as dataset:
        dataset.createDimension("time", records)
        time = dataset.createVariable("time", "f8", ("time",))
        time.units = REFERENCE_UNITS
        time.calendar = calendar
        time[:] = start + step * np.arange(records)
        dims = ("time",) if extra_dim is None else ("time", extra_dim)
        if extra_dim is not None:
            dataset.createDimension(extra_dim, 2)
        longwave = dataset.createVariable("FLDS", "f8", dims)
        longwave.units = units
        values = np.full(records, 400.0) if values is None else np.asarray(values)
        if extra_dim is None:
            longwave[:] = values
        else:
            longwave[:, :] = values[:, None] * np.array([1.0, 1.0])
    return path


def test_valid_file_reports_time_values_and_data_hash(tmp_path):
    path = write_longwave(tmp_path / "longwave.nc")
    expected = 1800.0 + 3600.0 * np.arange(4)
    series = load_longwave(path, expected_time=expected)
    np.testing.assert_array_equal(series.time, expected)
    np.testing.assert_array_equal(series.values, 400.0)
    assert series.metadata["records"] == 4
    assert series.metadata["units"] == "W/m2"

    changed = write_longwave(tmp_path / "changed.nc",
                             values=np.full(4, 401.0))
    assert load_longwave(changed, expected_time=expected).metadata[
        "sha256"] != series.metadata["sha256"]


def test_time_must_match_resampled_forcing_within_one_second(tmp_path):
    path = write_longwave(tmp_path / "longwave.nc")
    expected = 1800.0 + 3600.0 * np.arange(4)
    # One-second float32-style roundoff is tolerated and canonicalized.
    offset = write_longwave(tmp_path / "offset.nc", start=1801.0)
    np.testing.assert_array_equal(
        load_longwave(offset, expected_time=expected).time, expected)
    with pytest.raises(ValueError, match="does not align"):
        load_longwave(path, expected_time=expected + 2.0)
    with pytest.raises(ValueError, match="does not align"):
        load_longwave(path, expected_time=expected[:-1])


def test_subhourly_resampled_grid_is_accepted(tmp_path):
    # resample_step_seconds=1800 gives half-hour centers, not hourly centers.
    times = 900.0 + 1800.0 * np.arange(4)
    path = write_longwave(tmp_path / "half_hourly.nc", records=4, start=900.0,
                          step=1800.0)
    series = load_longwave(path, expected_time=times)
    np.testing.assert_array_equal(series.time, times)


def test_monthly_spacing_is_not_hourly_forcing(tmp_path):
    path = write_longwave(tmp_path / "monthly.nc", records=3,
                          step=30.0 * 86400.0)
    expected = 1800.0 + 3600.0 * np.arange(3)
    with pytest.raises(ValueError, match="does not align"):
        load_longwave(path, expected_time=expected)
    with pytest.raises(ValueError, match="sub-hourly"):
        load_longwave(path)


def test_units_calendar_shape_and_values_are_enforced(tmp_path):
    with pytest.raises(ValueError, match="W/m2"):
        load_longwave(write_longwave(tmp_path / "units.nc", units="K"))
    with pytest.raises(ValueError, match="noleap"):
        load_longwave(write_longwave(tmp_path / "calendar.nc",
                                     calendar="gregorian"))
    with pytest.raises(ValueError, match="one site"):
        load_longwave(write_longwave(tmp_path / "shape.nc", extra_dim="site"))
    with pytest.raises(ValueError, match="negative"):
        load_longwave(write_longwave(tmp_path / "negative.nc",
                                     values=np.full(4, -1.0)))
    with pytest.raises(ValueError, match="nonfinite"):
        load_longwave(write_longwave(tmp_path / "nan.nc",
                                     values=np.array([400.0] * 3 + [np.nan])))


def test_missing_variable_and_file_are_rejected(tmp_path):
    path = tmp_path / "empty.nc"
    with netcdf.Dataset(path, "w") as dataset:
        dataset.createDimension("time", 2)
        time = dataset.createVariable("time", "f8", ("time",))
        time.units = REFERENCE_UNITS
        time.calendar = "noleap"
        time[:] = [1800.0, 5400.0]
    with pytest.raises(ValueError, match="missing longwave variable"):
        load_longwave(path)
    with pytest.raises(FileNotFoundError, match="not found"):
        load_longwave(Path(tmp_path) / "absent.nc")


def test_optional_site_is_checked_when_present(tmp_path):
    path = write_longwave(tmp_path / "site.nc")
    with netcdf.Dataset(path, "a") as dataset:
        dataset.createDimension("lat", 1)
        dataset.createDimension("lon", 1)
        dataset.createVariable("LATIXY", "f8", ("lat", "lon"))[:] = 10.0
        dataset.createVariable("LONGXY", "f8", ("lat", "lon"))[:] = 280.1539
    with pytest.raises(ValueError, match="does not match forcing site"):
        load_longwave(path, site=(9.153, -79.8461))
    load_longwave(path, site=(10.0, -79.8461))
