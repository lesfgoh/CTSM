"""Bind archived Cheng parameter values to explicit model depth and PFT axes."""
from typing import NamedTuple

import numpy as np

from ..biogeophys.soil_hydraulics import SoilHydraulics, root_profile


class ChengMemberParameters(NamedTuple):
    hydraulics: SoilHydraulics
    fmax: float
    slope: float
    fover: float
    fdrain: float
    vcmax25: np.ndarray
    specific_leaf_area: np.ndarray
    background_mortality: np.ndarray
    leaf_root_lifetime_years: np.ndarray
    wood_density: np.ndarray
    root_a: np.ndarray
    root_b: np.ndarray

    def root_fractions(self, interfaces, *, active_layers):
        return root_profile(interfaces, self.root_a, self.root_b,
            active_layers=active_layers)


def bind_cheng_member(row, *, soil_groups, pft_groups, fmax_column):
    """Apply the documented 38-column schema with explicit provisional choices.

    soil_groups selects archived hydraulic groups 1–5 by physical model layer.
    pft_groups maps each model PFT to the archived early or late type. The
    caller must choose column 21 or 24 for fmax and record these choices with
    the run. The conventional root pair order is forward-symmetric.
    """
    soil = np.asarray(soil_groups)
    if (soil.ndim != 1 or not soil.size or not np.issubdtype(soil.dtype, np.integer)
            or np.any((soil < 1) | (soil > 5))):
        raise ValueError("provide one hydraulic group in 1–5 per model soil layer")
    pfts = tuple(pft_groups)
    if not pfts or any(group not in ("early", "late") for group in pfts):
        raise ValueError("map each model PFT to early or late")
    if not isinstance(fmax_column, (int, np.integer)) or fmax_column not in (21, 24):
        raise ValueError("explicitly select archived column 21 or 24 for fmax")

    values = row.as_dict()

    def layers(name):
        return np.array([values[f"{name}{group}"] for group in soil])

    def traits(name):
        return np.array([values[f"{name}_{group}"] for group in pfts])

    def runoff(column):
        return values[f"fmax_or_slope_col{column}"]

    hydraulics = SoilHydraulics(layers("watsat"), layers("ksat"),
        layers("sucsat"), layers("bsw"))
    return ChengMemberParameters(
        hydraulics, runoff(fmax_column), runoff(45 - fmax_column),
        values["fover"], values["fdrain"], traits("vcmax"), traits("slatop"),
        traits("mort"), traits("turnover"), traits("wood_density"),
        traits("roota"), traits("rootb"))
