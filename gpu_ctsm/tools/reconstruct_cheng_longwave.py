"""Generate a diagnostic longwave file from the Panama hourly TBOT and RH."""
import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr
from netCDF4 import date2num, num2date

from gpu_ctsm.driver.cheng_config import build_replay_inputs, load_config
from gpu_ctsm.io.forcing import REFERENCE_UNITS, vapor_pressure_from_rh
from gpu_ctsm.io.longwave import load_longwave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--history", required=True, type=Path,
                        help="archived Cheng monthly reference NetCDF")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    inputs = build_replay_inputs(load_config(args.config))
    method = inputs.config.resample_state_method
    if not inputs.cycles or method not in ("hold", "archive_lag"):
        parser.error("use the complete Panama forcing archive with hold or archive_lag")
    stride = 3600 // inputs.config.resample_step_seconds
    hourly = []
    for year in range(2003, 2017):
        for month in range(1, 13):
            path = inputs.config.forcing_directory / f"{year}-{month:02d}.nc"
            with xr.open_dataset(path, decode_times=False) as ds:
                temperature = np.asarray(ds.TBOT, dtype=np.float64).ravel()
                humidity = np.asarray(ds.RH, dtype=np.float64).ravel()
            vapor = vapor_pressure_from_rh(temperature, humidity)
            emissivity = .70 + 5.95e-7 * vapor * np.exp(1500 / temperature)
            flux = emissivity * 5.67e-8 * temperature**4
            hourly.append(flux)


    with xr.open_dataset(args.history, decode_times=False) as ds:
        reference = np.asarray(ds.FLDS.isel(sfc=0, lndgrid=0))
        calendar = ds.time.attrs.get("calendar")
        if calendar not in ("noleap", "365_day"):
            raise ValueError("history must use the no-leap calendar")
        dates = num2date(ds.time_bnds.values, ds.time.attrs["units"], calendar)
        bounds = date2num(dates, REFERENCE_UNITS, calendar)
    edges = np.r_[0, np.cumsum([len(flux) * 3600 for flux in hourly])]
    evaluation = inputs.cycles[-1]
    offset = (evaluation.model_start_year - evaluation.forcing_start_year) * 365 * 86400
    if not np.array_equal(bounds - offset, np.column_stack((edges[:-1], edges[1:]))):
        raise ValueError("history month bounds must match the forcing archive")
    if reference.shape != (len(hourly),) or not np.all(np.isfinite(reference)):
        raise ValueError("history must contain finite monthly FLDS throughout 2003–2016")
    values = np.repeat(np.concatenate(hourly), stride)
    if method == "archive_lag":
        values = np.roll(values, 1)
    indices = (edges // inputs.config.resample_step_seconds).astype(int)
    monthly = [np.mean(values[a:b]) for a, b in zip(indices[:-1], indices[1:])]
    error = np.asarray(monthly) - reference
    if (values.shape != inputs.forcing.time.shape or
            not np.all(np.isfinite(values) & (values >= 0.))):
        raise ValueError("reconstructed longwave does not cover the replay grid")
    attrs = {
        "provenance": (
            "Diagnostic reconstruction from archived TBOT and RH. CLM4 Eq. 17.9 "
            "emissivity, Tetens saturation pressure, hourly hold. The ELM "
            "sub-hourly recipe and host placement remain unverified."),
        "resampling_state_method": method,
        "monthly_reference_rmse_wm2": float(np.sqrt(np.mean(error**2))),
        "monthly_reference_max_abs_wm2": float(np.max(np.abs(error))),
    }
    output = xr.Dataset(
        {"FLDS": ("time", values, {"units": "W/m2"}),
         "LATIXY": inputs.static.latitude, "LONGXY": inputs.static.longitude},
        coords={"time": ("time", inputs.forcing.time,
                         {"units": REFERENCE_UNITS, "calendar": "noleap"})},
        attrs=attrs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_netcdf(args.output, engine="netcdf4")
    checked = load_longwave(args.output, expected_time=inputs.forcing.time,
                            site=(inputs.static.latitude, inputs.static.longitude))
    np.testing.assert_array_equal(checked.values, values)
    print(json.dumps({"records": values.size, **attrs}, indent=2))


if __name__ == "__main__":
    main()
