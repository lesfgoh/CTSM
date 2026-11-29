"""Validate the Cheng tropical forcing archive and emit a JSON manifest."""

import argparse
import hashlib
import json
from pathlib import Path

from netCDF4 import Dataset

from gpu_ctsm.io.forcing import load_forcing


def preflight(directory: Path) -> dict:
    names = {
        f"{year}-{month:02d}.nc"
        for year in range(2003, 2017)
        for month in range(1, 13)
    }
    entries = {path.name for path in directory.iterdir() if path.suffix == ".nc"}
    if entries != names:
        missing = ", ".join(sorted(names - entries)) or "none"
        extra = ", ".join(sorted(entries - names)) or "none"
        raise ValueError(f"missing monthly files: {missing}. Unexpected monthly files: {extra}")
    paths = [directory / name for name in sorted(names)]
    series = load_forcing(paths)
    expected_records = 14 * 365 * 24
    first, last = float(series.time[0]), float(series.time[-1])
    if len(series.time) != expected_records or (first, last) != (1800, expected_records * 3600 - 1800):
        raise ValueError(f"unexpected forcing coverage: {len(series.time)} records, {first} to {last}")

    files = []
    longwave_files = 0
    for path in paths:
        with Dataset(path) as dataset:
            longwave_files += "FLDS" in dataset.variables
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files.append({"name": path.name, "sha256": digest})

    return {
        "version": 1,
        "files": files,
        "record_count": len(series.time),
        "first_centered_seconds": first,
        "last_centered_seconds": last,
        "time_units": series.metadata["time_units"],
        "calendar": series.metadata["calendar"],
        "clock_basis": series.metadata["clock_basis"],
        "coordinates": {"latitude": series.latitude, "longitude": series.longitude},
        "longwave_present": longwave_files == len(paths),
        "longwave_files": longwave_files,
        "member_mapping": "unresolved",
        "cold_start": {
            "state_archived": False,
            "spinup_cycles": 9,
            "evaluation_cycles": 1,
            "evaluation_start": "2129-01-01",
            "final_checkpoint": "2143-01-01",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forcing_directory", type=Path)
    args = parser.parse_args()
    try:
        manifest = preflight(args.forcing_directory)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"preflight failed: {error}\n")
    print(json.dumps(manifest, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
