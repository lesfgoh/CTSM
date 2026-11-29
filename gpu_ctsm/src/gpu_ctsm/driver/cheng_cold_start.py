"""Join the archived member and native cold-start producers at 2003-01-01."""
from dataclasses import asdict, dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..biogeophys.ground_albedo import cold_ground_albedo
from .cheng_cold_checkpoint import ColdStartCheckpoint, assemble_cold_source_checkpoint
from .cheng_cold_cohorts import cold_start_cohorts
from .cheng_cold_column import ChengColdColumn, build_cheng_cold_column
from .cheng_cold_patch import cold_start_primary_patch
from .cheng_ctsm_traits import read_ctsm_cold_traits
from .cheng_fates_traits import FatesColdTraits, read_fates_cold_traits
from .cheng_parameters import ChengMemberParameters, bind_cheng_member


@dataclass(frozen=True)
class ChengColdSettings:
    ctsm_parameters: str
    fates_parameters: str
    soil_groups: tuple[int, ...]
    pft_groups: tuple[str, ...]
    source_pfts: tuple[str, ...]
    fmax_column: int
    site_area: float
    bedrock_layer: int
    decomposition_layers: int
    cohort_capacity: int
    leaf_age_capacity: int
    uptake_layers: int
    aquifer_temperature: float
    organic_fraction_squared: bool
    patch_capacity: int = 1
    use_aquifer_layer: bool = False


class ChengColdStart(NamedTuple):
    model: ColdStartCheckpoint
    column: ChengColdColumn
    member: ChengMemberParameters
    fates: FatesColdTraits
    manifest: dict


def build_cheng_cold_start(inputs, prepared, settings, history_definitions, *,
        organize, prepare_optics):
    """Assemble the selected two-type, competitive evergreen cold branch.

    The caller supplies physical canopy producers configured for the same
    member. organize(cold_patch, fates, member, column) returns organized patches.
    prepare_optics(patch, spread, fates, member, first_forcing) prepares the
    first geometry.
    """
    if len(settings.source_pfts) != len(settings.pft_groups):
        raise ValueError("each replay PFT needs a source PFT")
    timestep = inputs.forcing.metadata["record_seconds"]
    if any(float(definition.update_period) != timestep for definition in
            (history_definitions.fixed_day, history_definitions.acclimation,
             history_definitions.longterm)):
        raise ValueError("patch histories must use the replay record timestep")
    if inputs.forcing.time[0] != timestep / 2:
        raise ValueError("cold replay requires forcing from 2003-01-01")
    if not np.array_equal(prepared.fields.time, inputs.forcing.time):
        raise ValueError("prepared forcing must align with the FP64 archive times")
    first_forcing = jax.tree.map(lambda value: value[0], prepared.fields)
    if not bool(first_forcing.valid):
        raise ValueError("first prepared forcing record is invalid")
    member = bind_cheng_member(inputs.parameters, soil_groups=settings.soil_groups,
        pft_groups=settings.pft_groups, fmax_column=settings.fmax_column)
    ctsm = read_ctsm_cold_traits(settings.ctsm_parameters)
    fates = read_fates_cold_traits(settings.fates_parameters, settings.source_pfts,
        member=member)
    if any(name != "broadleaf_evergreen_tropical_tree" for name in fates.pft_names):
        raise ValueError("the selected cold branch requires evergreen tropical source PFTs")
    column = build_cheng_cold_column(inputs.static, member, ctsm,
        bedrock_layer=settings.bedrock_layer,
        decomposition_layers=settings.decomposition_layers,
        cohort_capacity=settings.cohort_capacity,
        aquifer_temperature=settings.aquifer_temperature,
        organic_fraction_squared=settings.organic_fraction_squared,
        use_aquifer_layer=settings.use_aquifer_layer)
    pfts = len(fates.pft_names)
    enabled = jnp.ones(pfts, dtype=bool)
    cohorts = cold_start_cohorts(settings.site_area, enabled, fates.density,
        fates.minimum_height, fates.allometry, capacity=settings.cohort_capacity,
        leaf_age_capacity=settings.leaf_age_capacity, uptake_layers=settings.uptake_layers,
        **fates.modes)
    patch = cold_start_primary_patch(settings.site_area, cohorts, enabled, fates.seed,
        history_definitions, 0., patch_capacity=settings.patch_capacity,
        soil_layers=member.hydraulics.porosity.size,
        landuse=0 if settings.patch_capacity == 1 else 1)
    ready = organize(patch, fates, member, column)
    model = assemble_cold_source_checkpoint(ready, column.land, column.biogeochemistry,
        lambda patch, spread: prepare_optics(patch, spread, fates, member, first_forcing),
        cold_ground_albedo(), pft_capacity=pfts, start_day_of_year=1,
        start_time_of_day=0., land_timestep=timestep,
        decomposition_layers=settings.decomposition_layers)
    manifest_settings = asdict(settings)
    if settings.patch_capacity == 1:
        # Retain the manifest for existing single-patch diagnostic restarts.
        manifest_settings.pop("patch_capacity")
    manifest = {**prepared.manifest, "reconstructed_initialization": {
        "settings": manifest_settings, "ctsm_sha256": ctsm.source_sha256,
        "fates_sha256": fates.source_sha256, "phenology": "evergreen, fully flushed",
        "thermal_porosity": "member override applied before thermal mixture",
    }}
    return ChengColdStart(model, column, member, fates, manifest)
