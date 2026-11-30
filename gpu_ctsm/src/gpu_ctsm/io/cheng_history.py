"""Monthly reference data for the 2129–2142 Panama evaluation."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChengMonthlyHistory:
    bounds: np.ndarray  # seconds since model year 2003, length months + 1
    values: dict[str, np.ndarray]
    units: dict[str, str]
    member_index: int


def load_cheng_monthly_history(path, *, member_index, fields):
    """Read a zero-based member without inferring CSV row alignment.

    BIOMASS_BY_PFT sums BIOMASS_AGEPFT over age using the archived map.
    Its columns are numeric source slots 1 and 2.
    """
    import xarray as xr

    fields = tuple(fields)
    if not fields or len(set(fields)) != len(fields):
        raise ValueError("select distinct monthly history fields")
    with xr.open_dataset(path, decode_times=False) as ds:
        if not isinstance(member_index, int) or not 0 <= member_index < ds.sizes["sfc"]:
            raise ValueError("history member must be a zero-based sfc index")
        time = ds["time"]
        if (time.attrs.get("calendar") != "365_day"
                or time.attrs.get("units") != "days since 2003-01-01 00:00:00"):
            raise ValueError("expected the archived 365-day model calendar")
        bounds = np.asarray(ds[time.attrs["bounds"]].values, dtype=np.float64)
        year_edges = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
        starts = ((2129 - 2003 + np.arange(14))[:, None] * 365 + year_edges[:-1]).ravel()
        expected = np.append(starts, (2143 - 2003) * 365)
        if (bounds.shape != (168, 2) or not np.array_equal(bounds[:, 0], expected[:-1])
                or not np.array_equal(bounds[:, 1], expected[1:])):
            raise ValueError("history bounds do not match the prescribed evaluation cycle")
        if ds.sizes.get("lndgrid") != 1:
            raise ValueError("expected a single Panama land grid cell")
        values, units = {}, {}
        for name in fields:
            by_pft = name == "BIOMASS_BY_PFT"
            variable = ds["BIOMASS_AGEPFT" if by_pft else name]
            if (not {"time", "sfc", "lndgrid"}.issubset(variable.dims)
                    or variable.attrs.get("cell_methods") != "time: mean"):
                raise ValueError(f"{name} must be a monthly member mean")
            selected = variable.isel(sfc=member_index, lndgrid=0)
            data = np.asarray(selected.transpose("time", ...).values, dtype=np.float64)
            if by_pft:
                pft_map = ds["fates_pftmap_levagepft"].isel(sfc=member_index)
                slots = np.asarray(pft_map.values)
                if (selected.dims != ("time", "fates_levagepft")
                        or pft_map.dims != ("fates_levagepft",)
                        or slots.shape != data.shape[1:]
                        or not np.array_equal(np.unique(slots), [1, 2])):
                    raise ValueError("expected archived age bins for numeric PFT slots 1 and 2")
                data = np.stack([data[:, slots == slot].sum(axis=1) for slot in (1, 2)], axis=1)
            values[name] = data
            units[name] = variable.attrs["units"]
        return ChengMonthlyHistory(expected.astype(np.float64) * 86400., values, units, member_index)


def compare_cheng_monthly_history(reference, ledger, units):
    """Return simulated minus ELM monthly means after checking coverage and units.

    A requested archive field without an equivalent accepted model ledger term
    or declared model unit is reported explicitly; no field is silently mapped
    onto a different physical quantity.
    """
    if (not np.array_equal(ledger.bounds, reference.bounds)
            or not np.array_equal(ledger.coverage, np.diff(reference.bounds))):
        raise ValueError("comparison requires complete coverage on the archived bounds")
    missing = sorted(name for name in reference.values
                     if name not in ledger.integrals or name not in units)
    if missing:
        raise ValueError("no equivalent model monthly term for archived field(s): "
                         + ", ".join(missing))
    duration = np.diff(reference.bounds)
    differences = {}
    for name, expected in reference.values.items():
        actual = np.asarray(ledger.integrals[name])
        if units[name] != reference.units[name] or actual.shape != expected.shape:
            raise ValueError(f"{name} must match archived units and axes")
        if not np.all(np.isfinite(actual) & np.isfinite(expected)):
            raise ValueError(f"{name} contains missing or nonfinite monthly data")
        differences[name] = actual / duration.reshape((-1,) + (1,) * (actual.ndim - 1)) - expected
    return differences
