"""Single-site/patch coupled prototype checkpoint, including phenology."""
from typing import NamedTuple


class EnvironmentalSiteState(NamedTuple):
    land: object
    plants: object
    clock: object
    phenology: object
    litter: object = None  # optional FragmentingLitter, initialize before compiled runs
    soil_litter_flux: object = None  # held chemical/decomp boundary, gC/m3/s
    respiration_hold: object = None  # FATES daily annualized cohort respiration, publish at midnight
    patch_npp: object = None  # signed source PARTEH patch export, held between dynamics calls
    patch_roots: object = None  # source patch roots/carbon/woody fraction, held between dynamics
    demography: object = None  # optional patch-first PatchState inventory
    patch_topology: object = None  # optional SourcePatchTopology alongside demography


class SourcePatchTopology(NamedTuple):
    next_identifier: object
    landuse_allowed: object
    patch_numbers: object
    resize_error: object  # cumulative numerical area-resize carbon, kgC
    spread: object = None  # site crown spread when canopy dynamics is configured
