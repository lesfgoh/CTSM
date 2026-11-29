"""Host-side reader for an explicit provided-longwave forcing file.

The forcing archive itself contains no longwave field, so a replay configured
with ``atmosphere.longwave.policy = "provided"`` must name an external file.
This reader enforces the documented contract rather than deriving or
interpolating a value:

* one NetCDF variable (default ``FLDS``) on the ``time`` dimension, in W/m2;
* a noleap/365-day calendar on a ``since`` time reference;
* exactly one nonnegative, finite value per *resampled* forcing timestamp;
* timestamps agreeing with the resampled forcing timestamps within one second
  (or, without expected times, forming a regular interval grid no coarser
  than hourly).

Monthly history means never satisfy the timestamp check: their spacing does
not divide one hour and they do not match hourly forcing. They are never
expanded here. No file operations occur inside JAX.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .forcing import REFERENCE_UNITS, _values

#: Normalized (spaces and carets removed) unit spellings accepted as W/m2.
_LONGWAVE_UNITS = {"w/m2", "wm-2"}
_TIME_TOLERANCE_SECONDS = 1.0


@dataclass(frozen=True)
class LongwaveSeries:
    """Explicit downwelling longwave aligned to resampled forcing records."""

    time: np.ndarray  # seconds since 2003-01-01 on the noleap calendar
    values: np.ndarray  # W/m2, one per time record
    metadata: dict


def _normalized_units(variable, name):
    units = getattr(variable, "units", "")
    if not isinstance(units, str) or not units.strip():
        raise ValueError(f"{name}: missing units attribute")
    return units.replace(" ", "").replace("^", "").lower()


def load_longwave(path, *, expected_time=None, variable="FLDS", site=None,
                  site_tolerance_degrees=1e-3) -> LongwaveSeries:
    """Read an explicit longwave file and validate its full file contract.

    ``expected_time`` is the resampled forcing time (seconds since
    2003-01-01). When supplied, records must match its shape and agree within
    one second, the same timestamp tolerance used by
    :func:`gpu_ctsm.io.load_forcing`; the expected values then become canonical
    so the strict exact-equality handshake in
    :meth:`gpu_ctsm.driver.cheng_config.ChengReplayInputs.prepare` accepts
    them.
    ``site`` is an optional ``(latitude, longitude)`` pair; latitude/longitude
    variables, when present, must agree with it.
    """
    from netCDF4 import Dataset, date2num, num2date

    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"longwave file not found: {source}")
    if not isinstance(variable, str) or not variable.strip():
        raise ValueError("longwave variable name must be nonempty")

    with Dataset(source) as dataset:
        if variable not in dataset.variables:
            raise ValueError(f"{source.name}: missing longwave variable {variable!r}")
        if dataset[variable].dimensions[:1] != ("time",) or int(
                np.prod(dataset[variable].shape[1:])) != 1:
            raise ValueError(
                f"{source.name}: {variable} must be time by one site, not "
                f"{dataset[variable].dimensions}")

        time_variable = dataset["time"]
        calendar = getattr(time_variable, "calendar", "")
        if calendar not in ("noleap", "365_day"):
            raise ValueError(
                f"{source.name}: expected a noleap/365_day calendar, not {calendar!r}")
        time_units = getattr(time_variable, "units", "")
        if not isinstance(time_units, str) or not time_units.strip():
            raise ValueError(f"{source.name}: time variable requires units")
        dates = num2date(_values(time_variable, "time"), time_units, calendar=calendar,
                         only_use_cftime_datetimes=True)
        seconds = np.asarray(
            date2num(dates, REFERENCE_UNITS, calendar="noleap"), dtype=np.float64)

        longwave = dataset[variable]
        units = _normalized_units(longwave, variable)
        if units not in _LONGWAVE_UNITS:
            raise ValueError(
                f"{source.name}: {variable} units must be W/m2, not "
                f"{getattr(longwave, 'units', None)!r}")
        values = _values(longwave, variable).reshape(-1)
        if values.size != seconds.size:
            raise ValueError(
                f"{source.name}: {variable} has {values.size} values for "
                f"{seconds.size} timestamps; expected one value per record")
        if np.any(values < 0.0):
            raise ValueError(f"{source.name}: {variable} contains negative values")

        if site is not None:
            latitude, longitude = (float(site[0]), float(site[1]))
            tolerance = float(site_tolerance_degrees)
            if "LATIXY" in dataset.variables and "LONGXY" in dataset.variables:
                file_latitude = float(_values(dataset["LATIXY"], "LATIXY").reshape(-1)[0])
                file_longitude = float(_values(dataset["LONGXY"], "LONGXY").reshape(-1)[0])
                file_longitude = (file_longitude + 180.0) % 360.0 - 180.0
                angular = abs((file_longitude - longitude + 180.0) % 360.0 - 180.0)
                if abs(file_latitude - latitude) > tolerance or angular > tolerance:
                    raise ValueError(
                        f"{source.name}: longwave site ({file_latitude}, "
                        f"{file_longitude}) does not match forcing site "
                        f"({latitude}, {longitude})")

        metadata = {
            "path": str(source.resolve()),
            "variable": variable,
            "units": "W/m2",
            "calendar": "noleap",
            "time_units": REFERENCE_UNITS,
            "source_time_units": time_units,
            "records": int(values.size),
            "sha256": sha256(
                np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest(),
        }

    if expected_time is not None:
        expected = np.asarray(expected_time, dtype=np.float64)
        if seconds.shape != expected.shape:
            raise ValueError(
                f"{source.name}: longwave time does not align with the resampled "
                f"forcing timestamps ({seconds.size} vs {expected.size} records)")
        if np.any(np.abs(seconds - expected) > _TIME_TOLERANCE_SECONDS):
            raise ValueError(
                f"{source.name}: longwave time does not align with the resampled "
                "forcing timestamps")
        # The forcing timestamps are canonical; return them so the existing
        # exact-equality handshake in ChengReplayInputs.prepare accepts the
        # record after the same one-second roundoff tolerance as the archive.
        seconds = expected.copy()
    elif seconds.size > 1:
        step = float(seconds[1] - seconds[0])
        per_hour = 3600.0 / step if step > 0.0 else 0.0
        if (step <= 0.0
                or not np.allclose(np.diff(seconds), step, rtol=0.0, atol=1e-6)
                or per_hour < 1.0 or abs(per_hour - round(per_hour)) > 1e-9):
            raise ValueError(
                f"{source.name}: longwave time is not a regular sub-hourly grid; "
                "monthly history means are not hourly forcing")

    return LongwaveSeries(seconds, np.ascontiguousarray(values, dtype="<f8"), metadata)


__all__ = ["LongwaveSeries", "load_longwave"]
