"""Standalone Panama native-treefall replay for one configured Cheng member.

This entry point joins the complete 2003--2016 forcing archive to the verified
native cold start and the daily/soil/gas source record. It is a diagnostic
example, not a reconstruction of the original ELM run: the archived restart and
run configuration are unavailable. Every provisional choice is printed and is
also stored in the accepted checkpoint configuration.

Run a bounded smoke (first 48 records of spin-up)::

    python examples/panama_replay.py --config panama.json --stop-record 48 \
        --chunk-size 48 --checkpoint runs/panama.npz

Continue the bounded smoke from that checkpoint through record 96::

    python examples/panama_replay.py --config panama.json --stop-record 96 \
        --chunk-size 48 --checkpoint runs/panama.npz

A configuration with ``atmosphere.longwave.policy = "provided"`` must name an
explicit file on the *resampled* forcing timestamps (no interpolation or
invention; monthly history means are not hourly forcing)::

    python examples/panama_replay.py --config panama.json \
        --longwave-file longwave_resampled.nc --checkpoint runs/panama.npz

The file contract is documented in ``docs/surface_and_forcing.md``. Its data
hash is recorded in the checkpoint configuration, so changing the file makes
resume fail instead of silently reusing the old state.

Run the complete archive (nine spin-up cycles and the evaluation cycle) and
compare the evaluation monthly GPP against an explicitly selected history
member::

    python examples/panama_replay.py --config panama.json \
        --checkpoint runs/panama.npz --history-reference \
        data/reference/Cheng_etal_ELMFATES_1000ensm_clm2h0.nc \
        --history-member 0 --history-fields GPP

The same comparison also supports archived incident, reflected and absorbed
shortwave (FSDS/FSR/FSA), total latent heat (EFLX_LH_TOT), sensible heat (FSH),
total liquid runoff (QRUNOFF), subsurface drainage (QDRAI) and mean
post-drainage water-table depth (ZWT)::

    --history-fields FSDS,FSR,FSA,EFLX_LH_TOT,FSH,QRUNOFF,QDRAI,ZWT

The shortwave terms are integrated only over accepted physical substeps; the
multi-patch path weights reflected and absorbed energy by active patch area,
and atmospheric incident shortwave comes from the forcing record.

Archived component or split fields without a standalone model ledger term are
reported as unmatched instead of being mapped onto a different quantity.

The member row selected by the configuration is positional. The archived
history member index is a separate, user-specified mapping; this example never
infers that the two agree.

Explicit gaps: the archived restart and original run configuration are
unavailable, the parameter-row-to-history/CTSM mapping is unproven, and the
native cold state, soil/patch groups, fmax column, fragmentation and methane
boundary settings are provisional. The daily FATES litter path now uses the
source CENTURY surface profile and temperature/moisture scalars evaluated from
the accepted pre-drainage soil snapshot, matching ``EcosystemDynamicsPreDrainage``
before ``HydrologyDrainage``; the stored pair is passed to FATES later rather
than recomputed from the post-drainage endpoint, and the same pre-drainage
snapshot feeds the soil reaction stage. The example uses the offline LILAC
calendar; NUOPC replay needs atmospheric calendar inputs that this entry point
does not supply.
"""
import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import vegetated_land as host
from source_environmental_record import (
    advance_tropical_demographic_day,
    cheng_daily_patch_options,
    make_cheng_replay_step,
)
from gpu_ctsm.biogeochem.allometry import height_allometry
from gpu_ctsm.biogeochem.cohort_phenology import CohortPhenologyParameters
from gpu_ctsm.biogeochem.decomposition_scalars import SURFACE_PROFILE_EXPONENT
from gpu_ctsm.biogeochem.running_summary import FixedWindowDefinition
from gpu_ctsm.biogeophys.vegetation_geometry import crown_area
from gpu_ctsm.demography.fusion import FusionExtra
from gpu_ctsm.demography.fusion_geometry import FusionGeometry
from gpu_ctsm.demography.patch_fusion import fuse_patch_cohorts
from gpu_ctsm.demography.patch_history import PatchHistoryDefinitions
from gpu_ctsm.demography.patch_spawn_cleanup import cleanup_spawn_patch
from gpu_ctsm.driver.cheng_cold_patch import (
    create_cheng_treefall_patch,
    organize_cold_start_canopy,
)
from gpu_ctsm.driver.cheng_cold_start import ChengColdSettings, build_cheng_cold_start
from gpu_ctsm.driver.cheng_config import build_replay_inputs, load_config
from gpu_ctsm.driver.cheng_ctsm_traits import read_ctsm_cold_traits
from gpu_ctsm.driver.cheng_decomposition_scalars import cheng_decomposition_inputs
from gpu_ctsm.driver.cheng_fates_traits import (
    cheng_fusion_geometry,
    map_fates_seed_litter,
)
from gpu_ctsm.driver.cheng_methane_site import read_cheng_methane_site
from gpu_ctsm.driver.cheng_soil_grid import cheng_ground_optics
from gpu_ctsm.driver.cheng_soil_methane import cheng_soil_methane_inputs
from gpu_ctsm.driver.cheng_soil_reactions import cheng_soil_reactions
from gpu_ctsm.driver.monthly import initialize_monthly
from gpu_ctsm.driver.replay import ReplayCheckpoint, demographic_gpp_integral
from gpu_ctsm.biogeochem.turnover import active_pools, carbon_total
from gpu_ctsm.driver.source_canopy_dynamics import organize_patch_canopy
from gpu_ctsm.driver.source_disturbance import (
    donate_cheng_treefall_patch,
    fuse_source_cohort_memory,
    fuse_source_patch_history,
)
from gpu_ctsm.driver.source_environment_record import prepare_source_site_phenology
from gpu_ctsm.driver.spinup import run_cheng_experiment
from gpu_ctsm.driver.vegetation_canopy import prepare_patch_vegetation_radiation
from gpu_ctsm.io.checkpoint import load_checkpoint, save_checkpoint
from gpu_ctsm.io.longwave import load_longwave
from gpu_ctsm.io.cheng_history import (
    compare_cheng_monthly_history,
    load_cheng_monthly_history,
)
from gpu_ctsm.state.litter import FragmentationParameters, TissueLitterParameters

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

TROPICAL_PFT = "broadleaf_evergreen_tropical_tree"
# Provisional archived member mappings used by the verified native-treefall
# setup (tests/test_cheng_cold_cohorts.py). They are recorded, never inferred.
SOIL_GROUPS = (1, 1, 2, 2, 3, 3, 4, 4, 5, 5)
PFT_GROUPS = ("early", "late")
SOURCE_PFTS = (TROPICAL_PFT, TROPICAL_PFT)
FMAX_COLUMN = 21

# Monthly ledger means divide integrated amounts by the accepted interval.
# Archived units are the exact NetCDF attributes: EFLX_LH_TOT and FSH are
# W/m^2 gridcell-mean fluxes positive to the atmosphere; QRUNOFF is total
# liquid runoff in mm/s and excludes QSNWCPICE (solid snow-capping export).
PANAMA_CANOPY_TEMPERATURE_BOUNDS = (230., 350.)


HISTORY_UNITS = {
    "water_input": "mm/s",
    "water_loss": "mm/s",
    "energy_input": "W/m^2",
    "energy_output": "W/m^2",
    # Accepted-substep broadband shortwave receipts; atmospheric incident plus
    # patch-area reflected and canopy+ground absorbed energy.
    "FSDS": "W/m^2",
    "FSR": "W/m^2",
    "FSA": "W/m^2",
    "ELAI": "m^2/m^2",
    "ESAI": "m^2/m^2",
    "GPP": "gC/m^2/s",
    "BIOMASS_BY_PFT": "kg C / m2",
    "EFLX_LH_TOT": "W/m^2",
    "FSH": "W/m^2",
    "FSH_V": "W/m^2",
    "FSH_G": "W/m^2",
    "QRUNOFF": "mm/s",
    "QDRAI": "mm/s",
    "ZWT": "m",
}
# Archived variables that tempt a one-to-one mapping but have no standalone
# accepted model ledger term. They are rejected explicitly, never aliased.
UNMATCHED_HISTORY_FIELDS = {
    "GPP_CANOPY": "the model ledger stores total GPP only",
    "GPP_UNDERSTORY": "the model ledger stores total GPP only",
    "FCEV": "the model ledger stores total latent heat only",
    "FCTR": "the model ledger stores total latent heat only",
    "FGEV": "the model ledger stores total latent heat only",
    "QOVER": "the model ledger stores total liquid runoff only",
    "QH2OSFC": "the model ledger stores total liquid runoff only",
    "QRGWL": "the model ledger stores total liquid runoff only (baseflow included)",
    "QSNWCPICE": "the model does not represent snow capping",
    "QFLX_ICE_DYNBAL": "the model has no dynamic land-cover conversion runoff",
    "QFLX_LIQ_DYNBAL": "the model has no dynamic land-cover conversion runoff",
    "EFLX_LH_TOT_R": "the model has a single surface type, not rural/urban splits",
    "FSH_R": "the model has a single surface type, not rural/urban splits",
    "QRUNOFF_R": "the model has a single surface type, not rural/urban splits",
}
# Four accepted physical/biogeochemical budget residuals, in this order:
# Field order matches make_cheng_replay_step.
BUDGET_NAMES = ("water_mm", "energy_w_m2", "carbon_g_m2", "nitrogen_g_m2")
REPLAY_GATE_NAMES = ("physical_interval", "environment", "daily_dynamics",
                     "record_packet", "biogeochemistry", "source_commit", "monthly_ledger")
BUDGET_TOLERANCES = np.array([1e-7, 1e-4, 1e-8, 1e-9])

# Explicit provisional daily/soil-gas choices from the verified example setup.
PROVISIONAL_FRAGMENTATION = FragmentationParameters(
    jnp.array([.52, .383, .383, .19]), 1., 10)
PROVISIONAL_GROUND_CONDUCTANCE = .005
PROVISIONAL_MICROTOPOGRAPHY_SIGMA = .05


def evaluation_bounds():
    """The 168 prescribed evaluation month bounds (2129--2143, 365-day)."""
    days = np.tile([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], 14)
    start = (2129 - 2003) * 365 * 86400
    return start + np.cumsum(np.insert(days, 0, 0)) * 86400.


def history_template():
    """Conservative monthly ledger template in the documented mean units."""
    return {name: np.zeros(len(PFT_GROUPS)) if name == "BIOMASS_BY_PFT" else 0.
            for name in HISTORY_UNITS}


def biomass_by_pft(patches, site_area):
    """Live cohort biomass by numeric source slot, in kg C per site m²."""
    cohorts = patches.cohorts
    active = patches.active[:, None] & cohorts.active
    mass = carbon_total(active_pools(cohorts.plants.carbon, active))
    mass *= jnp.where(active, cohorts.number, 0.)
    slots = jnp.arange(len(PFT_GROUPS))
    return jnp.sum(jnp.where(cohorts.pft[..., None] == slots, mass[..., None], 0.),
                   axis=(0, 1)) / site_area


def patch_history_definitions(update_period):
    """Source running-summary definitions at the replay record timestep."""
    def window(hours):
        return FixedWindowDefinition(
            jnp.array(hours * 3600.), jnp.array(update_period),
            jnp.array(int(hours * 3600. / update_period), jnp.int32))

    return PatchHistoryDefinitions(window(24), window(4), window(12), None)


# Native canopy-organization/litter helpers. These are the verified example
# setup, kept here so this entry point has no test imports.
def cohort_fusion_geometry(a, b, p):
    total = a.number * a.plants.diameter + b.number * b.plants.diameter
    return FusionGeometry(
        total / p.number,
        (a.number * a.height + b.number * b.height) / p.number,
        p.number, total, total, jnp.array(False), jnp.array(True))


def tissue_litter_mapping(s):
    n = s.active.size
    return (
        jnp.tile(jnp.array([.2, .3, .5]), (n, 1)),
        TissueLitterParameters(
            jnp.ones(n, bool), jnp.full(n, .7),
            jnp.tile(jnp.array([.4, .35, .25]), (n, 1)),
            jnp.tile(jnp.array([.3, .4, .3]), (n, 1)),
            jnp.tile(jnp.array([.1, .2, .3, .4]), (n, 1))))


def extra_area(s, a):
    return FusionExtra(s.memory.extra, jnp.array(True))


def extra_transfer(s, source, copy, a, updated):
    return FusionExtra(s.memory.extra, jnp.array(True))


def gather(pft_traits, inventory):
    index = jnp.where(inventory.active, inventory.pft, 0)
    return jax.tree.map(lambda x: jnp.broadcast_to(x, (2,))[index], pft_traits)


def make_settings(args):
    """Bind the explicitly provisional native cold-start settings."""
    native = args.native_treefall
    site_area = args.site_area if args.site_area is not None else (10000. if native else 1.)
    patch_capacity = (args.patch_capacity if args.patch_capacity is not None
                      else (3 if native else 1))
    ctsm = args.ctsm_parameters or str(
        DATA / "reference/ctsm_defaults/ctsm60_params.c260518.nc")
    fates = args.fates_parameters or str(
        HERE.parents[1] / "src/fates/parameter_files/fates_params_default.json")
    for label, path in (("CTSM cold parameters", ctsm), ("FATES parameters", fates)):
        if not Path(path).is_file():
            raise SystemExit(f"{label} not found: {path}")
    return ChengColdSettings(
        ctsm_parameters=ctsm,
        fates_parameters=fates,
        soil_groups=tuple(args.soil_groups),
        pft_groups=tuple(args.pft_groups),
        source_pfts=tuple(SOURCE_PFTS),
        fmax_column=args.fmax_column or FMAX_COLUMN,
        site_area=float(site_area),
        bedrock_layer=10,
        decomposition_layers=10,
        cohort_capacity=6,
        leaf_age_capacity=1,
        uptake_layers=3,
        aquifer_temperature=274.,
        organic_fraction_squared=False,
        patch_capacity=int(patch_capacity),
        use_aquifer_layer=args.archive_groundwater,
    )


def build_native_cold_start(inputs, prepared, settings, update_period):
    """Native cold start from the verified team setup, without test assertions."""
    def organize(cold, fates, member, column):
        layers = member.hydraulics.porosity.size

        def crown(cohorts, spread):
            allom = gather(fates.allometry, cohorts)
            diameter = cohorts.plants.diameter
            active = cohorts.active
            height = height_allometry(diameter, allom.height, mode=5, active=active)
            return crown_area(diameter, height, allom.leaf,
                gather(fates.crown, cohorts), spread, 0., leaf_mode=2, active=active)

        def litter(cohorts):
            _, traits = tissue_litter_mapping(cohorts)
            roots = member.root_fractions(
                column.column.grid.interfaces, active_layers=layers)[:, :layers]
            return roots[jnp.where(cohorts.active, cohorts.pft, 0)], traits

        def patch_canopy(patch, spread):
            return organize_patch_canopy(
                patch, lambda s: crown(s, spread), cohort_fusion_geometry, litter,
                competition_exponent=2., size_tolerance=.01, age_tolerance=.4,
                max_cohorts=6, nclmax=2, pft_capacity=2, max_fusion_passes=1,
                max_layers=3, extra_area_update=extra_area,
                extra_transfer=extra_transfer, extra_fusion=fuse_source_cohort_memory)

        return organize_cold_start_canopy(
            cold, jnp.sum(cold.patches.area), .9,
            lambda p, s: crown(p.cohorts, s), lambda p: p.cohorts.active, patch_canopy)

    def optics(patch, spread, fates, member, record):
        env = host.LeafEnvironment(
            record.temperature, record.specific_humidity, record.pressure,
            record.co2_partial_pressure, record.oxygen_partial_pressure, 100., .8,
            record.coszen, record.direct_shortwave, record.diffuse_shortwave)
        vcmax = gather(member.vcmax25, patch.cohorts)
        traits = host.CanopyTraits(
            vcmax, 1.67 * vcmax, 1e6, 1.5, .00963, 2.43, 2.525e-6, host.RATES)
        return prepare_patch_vegetation_radiation(
            patch, gather(fates.allometry, patch.cohorts),
            gather(fates.crown, patch.cohorts), host.AREA, spread, host.WIDTHS,
            host.OPTICS, traits, env, strata=2, height_mode=5, leaf_mode=2)

    return build_cheng_cold_start(
        inputs, prepared, settings, patch_history_definitions(update_period),
        organize=organize, prepare_optics=optics)


def methane_paths():
    defaults = DATA / "reference/ctsm_defaults"
    return (
        defaults / "finundated_inversiondata_0.9x1.25_c170706.nc",
        defaults / "finundated_inversiondata_0.9x1_ESMFmesh_cdf5_130621.nc",
        DATA / "generated/methane_tws/weights.nc",
    )


def pre_drainage_soil(prepared):
    """Accepted record pre-drainage column, the soil-BGC producer input.

    Source order is ``EcosystemDynamicsPreDrainage`` (scalar pair and soil
    reactions) before ``HydrologyDrainage``; ``clm_fates%dynamics_driv`` later
    reads the stored pair. The completed record endpoint retains that
    pre-drainage snapshot next to the post-drainage stores. Missing snapshots
    are an error rather than a reason to recompute from the wrong state.
    """
    endpoint = getattr(prepared.interval, "endpoint", None)
    water = None if endpoint is None else getattr(endpoint, "water", None)
    pre = None if water is None else getattr(water, "pre_drainage", None)
    if pre is None:
        raise ValueError("accepted pre-drainage soil snapshot required for "
                         "source decomposition scalars")
    return pre.soil


def daily_decomposition_inputs(prepared, member, grid, defaults, settings):
    """Source CENTURY scalars/profile from the accepted pre-drainage soil.

    The pair is the one the soil reaction stage derives from the same
    pre-drainage snapshot, before record drainage. It is not recomputed from
    the post-drainage endpoint. This replaces the previous uniform surface
    profile and unit temperature/moisture scalars.
    """
    return cheng_decomposition_inputs(
        pre_drainage_soil(prepared), member.hydraulics, grid,
        defaults.reactions.scalars,
        decomposition_layers=settings.decomposition_layers)


def build_replay_step(inputs, prepared, settings, cold, *, native_treefall, archive_topmodel=False,
                      source_ordered_soil=False):
    """Compose the verified native-treefall daily, optics and soil/gas path."""
    update_period = int(inputs.forcing.metadata["record_seconds"])
    grid = cold.column.column.grid
    layers = cold.member.hydraulics.porosity.size
    decomp = settings.decomposition_layers
    site_area = settings.site_area
    column = host.VegetatedColumn(
        grid, cold.member.hydraulics, cold.column.thermal, layers)
    roots = cold.member.root_fractions(grid.interfaces, active_layers=layers)
    woody = jnp.ones(2, dtype=bool)
    patch = jax.tree.map(lambda x: x[0], cold.model.checkpoint.site.demography)
    vcmax = gather(cold.member.vcmax25, patch.cohorts)
    canopy = host.VegetatedCanopy(
        gather(cold.fates.allometry, patch.cohorts),
        gather(cold.fates.crown, patch.cohorts), host.AREA, host.WIDTHS,
        host.OPTICS, host.CanopyTraits(
            vcmax, 1.67 * vcmax, 1e6, 1.5, .00963, 2.43, 2.525e-6, host.RATES),
        cold.fates.modes["height_mode"], cold.fates.modes["leaf_mode"])

    defaults = read_ctsm_cold_traits(settings.ctsm_parameters)
    groundwater = None
    if settings.use_aquifer_layer:
        from gpu_ctsm.driver.groundwater import GroundwaterParameters
        groundwater = GroundwaterParameters(
            cold.member.slope, 1. / cold.member.fdrain,
            defaults.drainage.minimum_yield, 5000., defaults.drainage.ice_exponent)
        lateral = perched = None
    else:
        lateral, perched = defaults.drainage.bind(
            bedrock_layer=settings.bedrock_layer,
            slope_degrees=inputs.static.topography["SLOPE"])
    paths = methane_paths()
    if not all(path.is_file() for path in paths):
        raise SystemExit("methane mapping inputs unavailable: "
                         + ", ".join(str(path) for path in paths))
    methane_site = read_cheng_methane_site(inputs, *paths)
    reactions = cheng_soil_reactions(
        cold.column, cold.member, defaults,
        carbon_litter=jnp.zeros((3, decomp)),
        nitrogen_litter=jnp.zeros((3, decomp)),
        ammonium_import=jnp.zeros(decomp), nitrate_import=jnp.zeros(decomp))

    # Site phenology uses the verified fully-flushed evergreen setup; daily
    # cohort options use the separate woody cohort flag array.
    from gpu_ctsm.biogeochem.site_phenology import SitePhenologyParameters

    site_phenology = SitePhenologyParameters(
        10., 0., -.01, 10., 5., 30., 2., jnp.ones(2, dtype=jnp.int32),
        jnp.full(2, .1), jnp.full(2, .4), jnp.full(2, 30.),
        cold.fates.turnover.leaf_lifetime)
    cohorts_phenology = CohortPhenologyParameters(
        jnp.ones(2, dtype=jnp.int32), woody, 0., 0., 0., 1.)
    definitions = patch_history_definitions(update_period)
    depths = grid.thickness[:decomp]
    decomp_id = jnp.arange(decomp)
    spread = cold.model.checkpoint.site.patch_topology.spread

    def daily_options(current, day, decomposition, disturbance_fraction=0.):
        return cheng_daily_patch_options(
            current, day, cold.fates, roots[:, :decomp], cohorts_phenology,
            spread=spread,
            surface_profile=decomposition.surface_profile,
            fragmentation=PROVISIONAL_FRAGMENTATION,
            temperature_scalar=decomposition.temperature_scalar,
            moisture_scalar=decomposition.moisture_scalar,
            external_seed_import=jnp.zeros(2), dispersal_fraction=jnp.zeros(2),
            disturbance_fraction=disturbance_fraction,
            other_disturbance=jnp.zeros(3), landuse_rates=jnp.zeros(1))

    def cleanup(candidate):
        return cleanup_spawn_patch(
            candidate, daily_geometry, litter_mapping, pft_capacity=2, nclmax=2,
            size_tolerance=.01, age_tolerance=.4, max_cohorts=6,
            max_fusion_passes=1, extra_fusion=fuse_source_cohort_memory)

    def daily_geometry(current, donor, fused):
        return cheng_fusion_geometry(
            current, donor, fused, cold.fates, spread, 0.)

    def litter_mapping(inventory):
        _, tissue = map_fates_seed_litter(
            cold.fates, inventory, woody=woody,
            external_import=jnp.zeros(2), dispersal_fraction=jnp.zeros(2),
            disturbance_fraction=0.)
        index = jnp.where(inventory.active, inventory.pft, 0)
        return (jnp.where(inventory.active[:, None], roots[index, :decomp], 0.),
                tissue)

    treefall_fraction = (
        cold.fates.treefall.disturbance_fraction if native_treefall else 0.)

    def transfer(donor, receiver, area):
        return donate_cheng_treefall_patch(
            donor, receiver, area, cold.fates, roots[:, :decomp], woody,
            enabled=native_treefall)

    def fuse(candidate):
        return fuse_patch_cohorts(
            candidate, daily_geometry, pft_capacity=2, size_tolerance=.01,
            age_tolerance=.4, max_cohorts=6, max_passes=1,
            extra_fusion=fuse_source_cohort_memory)

    def full_day(site, prepared_day, payload):
        cover = jnp.sum(site.demography.canopy.crown_area, axis=-1)
        decomposition = daily_decomposition_inputs(
            prepared_day, cold.member, grid, defaults, settings)
        day = prepare_source_site_phenology(
            site, prepared_day, inputs.static.latitude, payload.day_of_year,
            site_phenology, cover, grid, cold.member.hydraulics, roots, layers,
            hydrologic_layers=layers)
        # Invalid decomposition state rejects the daily gate rather than
        # substituting a placeholder scalar.
        day = day._replace(valid=day.valid & decomposition.valid)

        def create(area, landuse, label, identifier):
            return create_cheng_treefall_patch(
                patch, area, landuse, label, identifier, definitions,
                payload.time_of_day)

        return advance_tropical_demographic_day(
            site, prepared_day, day,
            lambda _, current, window, candidate_day: daily_options(
                current, candidate_day, decomposition, treefall_fraction),
            site_area=site_area, create_patch=create, transfer=transfer,
            cleanup=cleanup, cohort_fusion=fuse, canopy_update=None,
            litter_boundary=dict(
                decomp_thickness=depths, decomp_id=decomp_id,
                max_rooting_index=decomp, wood_cellulose=.7, wood_lignin=.3,
                seed_leaf_chemistry=cold.fates.seeds.leaf_chemistry),
            structure_options=dict(
                pft_capacity=2, driver_landuse=jnp.ones(1),
                min_landuse_fraction=.001,
                maxpatches_by_landuse=(2 if native_treefall else 1,),
                profile_tolerance=0., max_fusion_passes=1,
                patch_extra=fuse_source_patch_history))

    def traits_for(current):
        result = canopy._replace(
            allometry=gather(cold.fates.allometry, current.cohorts),
            crown=gather(cold.fates.crown, current.cohorts))
        current_vcmax = gather(cold.member.vcmax25, current.cohorts)
        return result._replace(traits=canopy.traits._replace(
            vcmax25top=current_vcmax, jmax25top=1.67 * current_vcmax))

    def bgc_inputs(candidate, payload):
        inventory = candidate.demography
        return cheng_soil_methane_inputs(
            cold.column, cold.member, defaults, reactions, methane_site,
            payload.forcing, ground_conductance=PROVISIONAL_GROUND_CONDUCTANCE,
            microtopography_sigma=PROVISIONAL_MICROTOPOGRAPHY_SIGMA,
            surface_fraction=0., active_layer=0., previous_active_layer=0.,
            bedrock_layer=settings.bedrock_layer,
            patch_weight=jnp.where(
                inventory.active, inventory.area / site_area, 0.),
            patch_vegetated=inventory.active
                & jnp.any(inventory.cohorts.active, axis=1))

    def history(old, out):
        interval = out.record.interval
        surface = interval.integrated_rates.surface_fluxes
        if surface is None:
            raise ValueError("accepted interval lacks surface flux rates")
        shortwave = getattr(surface, "shortwave", None)
        if shortwave is None:
            raise ValueError("accepted interval lacks shortwave history rates")
        return dict(
            water_input=interval.water_input, water_loss=interval.water_loss,
            energy_input=interval.energy_input, energy_output=interval.energy_output,
            GPP=demographic_gpp_integral(
                old.demography, interval.integrated_rates.carbon.gross, site_area),
            BIOMASS_BY_PFT=interval.elapsed * biomass_by_pft(
                out.checkpoint.site.demography, site_area),
            # Accepted-substep integrals; monthly means divide by the accepted
            # interval. Sign and area conventions match the archived fields.
            # Record-length deferred drainage is added at completion.
            EFLX_LH_TOT=surface.latent_heat, FSH=surface.sensible_heat,
            FSH_V=surface.canopy_sensible_heat, FSH_G=surface.ground_sensible_heat,
            QRUNOFF=surface.runoff,
            # Actual patch shortwave response; reflected energy is never a
            # budget residual. Multi-patch producers area-weight these terms.
            FSDS=shortwave.incident, FSR=shortwave.reflected,
            FSA=shortwave.absorbed,
            ELAI=shortwave.exposed_leaf_area_index,
            ESAI=shortwave.exposed_stem_area_index,
            # Both Panama drainage paths finish once at the record boundary.
            QDRAI=interval.elapsed * interval.endpoint.water.aquifer.baseflow,
            ZWT=interval.elapsed * interval.state.land.aquifer.water_table_depth)

    step = make_cheng_replay_step(
        column=column, drainage=lateral, perched=perched, roots=roots,
        aboveground=cold.fates.allometry.woody.aboveground_fraction,
        woody=woody, site_area=site_area, canopy_config=traits_for,
        daily=full_day, soil_methane=bgc_inputs,
        next_ground=lambda state, _: cheng_ground_optics(
            inputs.static, grid, state),
        canopy_temperature_bounds=PANAMA_CANOPY_TEMPERATURE_BOUNDS,
        topmodel_parameters=((cold.member.fmax, cold.member.fover) if archive_topmodel else None),
        groundwater_parameters=groundwater,
        phase_change_model="source_ordered" if source_ordered_soil else "clapp_hornberger",
        history=history, return_interval_trace=True)
    return step, site_area


def provisional_inputs(inputs, settings, args):
    """Explicit list of choices that are not recovered historical values."""
    return {
        "warning": (
            "Diagnostic cold-start replay; the archived restart and original "
            "ELM configuration are unavailable."),
        "parameter_row": {
            "member_index": inputs.config.member_index,
            "selection": inputs.parameters.selection_basis,
            "history_mapping": inputs.parameters.history_mapping,
            "ctsm_mapping": inputs.parameters.ctsm_mapping,
        },
        "cold_start": {
            "state_archived": inputs.config.cold_start.state_archived,
            "source": inputs.config.cold_start.source,
            "assumptions": list(inputs.config.cold_start.assumptions),
            "soil_groups": list(settings.soil_groups),
            "pft_groups": list(settings.pft_groups),
            "source_pfts": list(settings.source_pfts),
            "fmax_column": settings.fmax_column,
            "site_area": settings.site_area,
            "patch_capacity": settings.patch_capacity,
            "aquifer_temperature": settings.aquifer_temperature,
        },
        "atmosphere": {
            "clock_basis": inputs.config.clock_basis,
            "longwave_policy": inputs.config.longwave.policy,
            "night_shortwave": inputs.config.night_shortwave,
            "longwave_constant_wm2": inputs.config.longwave.constant_wm2,
        },
        "daily_and_soil_gas": {
            "fragmentation_wood_rates": [.52, .383, .383, .19],
            "fragmentation_fine_rate": 1.,
            "surface_profile": (
                "source FatesSoilBGCFluxMod midpoint exponential "
                f"(surfprof_exp={SURFACE_PROFILE_EXPONENT:g}) over decomposition thickness"),
            "temperature_scalar": (
                "source CENTURY Q10 normalized at 15 C from accepted "
                "pre-drainage soil temperature"),
            "moisture_scalar": (
                "source HLM soilpsi log response from accepted "
                "pre-drainage soil liquid"),
            "decomposition_scalar_state": (
                "accepted pre-drainage soil snapshot used by the soil "
                "reaction stage"),
            "other_disturbance": "zero",
            "landuse_rates": "zero",
            "ground_conductance": PROVISIONAL_GROUND_CONDUCTANCE,
            "microtopography_sigma": PROVISIONAL_MICROTOPOGRAPHY_SIGMA,
            "native_treefall": bool(args.native_treefall),
        },
        "configured_provisional": dict(inputs.config.provisional),
    }


def load_replay_longwave(inputs, args):
    """Return ``(values, time)`` for the configured provided-longwave policy.

    Constant-policy runs keep the historical no-file path. A file supplied to a
    constant policy is rejected rather than ignored. The reader enforces the
    strict time/shape/unit handshake against the resampled forcing records.
    """
    if inputs.policy.longwave != "provided":
        if args.longwave_file is not None:
            raise SystemExit(
                "--longwave-file requires atmosphere.longwave.policy=provided; "
                "the configuration selects a constant")
        return None, None
    if args.longwave_file is None:
        raise SystemExit(
            "atmosphere.longwave.policy=provided requires --longwave-file")
    try:
        series = load_longwave(
            args.longwave_file, variable=args.longwave_variable,
            expected_time=inputs.forcing.time,
            site=(inputs.forcing.latitude, inputs.forcing.longitude),
            site_tolerance_degrees=inputs.config.site.tolerance_degrees)
    except (OSError, ValueError) as error:
        raise SystemExit(f"provided longwave file rejected: {error}") from error
    return series.values, series.time


def provided_longwave_configuration(inputs, args, prepared):
    """Content identity for a provided-longwave checkpoint, or ``None``.

    Only provided-policy runs add this key, so constant-policy checkpoint
    configurations remain byte-for-byte compatible with earlier files.
    """
    if inputs.policy.longwave != "provided":
        return None
    digest = prepared.manifest.get("provided_longwave_sha256")
    if not digest:
        raise ValueError("provided longwave is missing its data hash")
    return {
        "file": str(Path(args.longwave_file).expanduser().resolve()),
        "variable": args.longwave_variable,
        "records": int(np.asarray(prepared.fields.longwave).size),
        "sha256": digest,
    }


def checkpoint_configuration(inputs, settings, args, cold, prepared):
    """Stable JSON identity for accepted restart files."""
    reconstructed = cold.manifest["reconstructed_initialization"]
    cold_settings = asdict(settings)
    if not cold_settings.get("use_aquifer_layer"):
        cold_settings.pop("use_aquifer_layer", None)
    configuration = {
        "schema": "panama-replay-example-v1",
        "replay_config": inputs.config.to_mapping(),
        "member_row_sha256": hashlib.sha256(json.dumps(
            inputs.parameters.as_dict(), sort_keys=True, allow_nan=False
        ).encode("utf-8")).hexdigest(),
        "cold_start_settings": cold_settings,
        "parameter_sha256": {
            "ctsm": reconstructed["ctsm_sha256"],
            "fates": reconstructed["fates_sha256"],
        },
        "coupler": args.coupler,
        "native_treefall": bool(args.native_treefall),
        # Recorded so a restart made with these driving inputs is not silently
        # interchanged with earlier unit-scalar/uniform-profile checkpoints.
        "daily_decomposition": {
            "surface_profile": "fates_soil_bgc_midpoint_exponential",
            "surface_profile_exponent": SURFACE_PROFILE_EXPONENT,
            "temperature_scalar": "century_q10_normalized",
            "moisture_scalar": "hlm_soilpsi_log",
            "input_state": "accepted_pre_drainage_soil",
            "producer_order": "ecosystem_dynamics_pre_drainage_before_drainage",
            "decomposition_layers": settings.decomposition_layers,
        },
        "history_reference": (
            None if args.history_reference is None
            else str(Path(args.history_reference).resolve())),
        "history_member": args.history_member,
        "history_fields": list(args.history_fields or ()),
        "monthly_units": dict(HISTORY_UNITS),
    }
    if getattr(args, "source_ordered_soil", False):
        configuration["soil_heat_phase"] = "source_ordered"
    if getattr(args, "archive_topmodel", False):
        configuration["surface_runoff"] = "archive_topmodel"
    provided = provided_longwave_configuration(inputs, args, prepared)
    if provided is not None:
        configuration["provided_longwave"] = provided
    return configuration


def load_replay_checkpoint(path, cold_checkpoint, configuration):
    """Load either a spin-up or an evaluation checkpoint with its ledger."""
    templates = [
        ReplayCheckpoint(cold_checkpoint, None, jnp.array(0, jnp.int32)),
        ReplayCheckpoint(
            cold_checkpoint,
            initialize_monthly(evaluation_bounds(), history_template()).state,
            jnp.array(0, jnp.int32)),
    ]
    legacy = False
    if "member_row_sha256" in configuration:
        with np.load(path, allow_pickle=False) as archive:
            stored = json.loads(str(archive["manifest"]))["configuration"]
        legacy = "member_row_sha256" not in stored
    failure = None
    for template in templates:
        # A spin-up checkpoint has no monthly ledger, so its saved monthly-unit
        # inventory cannot affect the restored state. Ignoring only that key
        # keeps spin-up files valid when the evaluation ledger gains fields.
        ignore = ("monthly_units",) if template.monthly is None else ()
        if legacy:
            ignore += ("member_row_sha256",)
        try:
            restored = load_checkpoint(
                path, template, configuration,
                ignore_configuration_keys=ignore)
            if legacy:
                print("legacy checkpoint has no parameter-row hash; "
                      "the original row values cannot be verified", file=sys.stderr)
            return restored
        except ValueError as error:
            failure = error
    raise failure


def advance_record(step):
    """Reject a record unless all gates and all four budgets accept it."""
    def advance(state, record):
        proposed, accepted, gates, residual, trace = step(state, record)
        accepted = bool(accepted)
        residual = np.asarray(residual)
        budget_ok = np.abs(residual) < BUDGET_TOLERANCES
        if not (accepted and np.all(budget_ok)):
            failed_gates = [name for name, passed in zip(REPLAY_GATE_NAMES, np.asarray(gates))
                            if not passed]
            budget_values = dict(zip(BUDGET_NAMES, residual.tolist()))
            failed_budgets = [name for name, passed in zip(BUDGET_NAMES, budget_ok)
                              if not passed]
            print(
                f"record {int(state.records) + 1} rejected: "
                f"failed_gates={failed_gates} failed_budgets={failed_budgets} "
                f"residual={budget_values}",
                file=sys.stderr)
            if not bool(gates[0]):
                used = np.asarray(trace.used)
                attempts = [
                    (float(elapsed), float(timestep), valid.tolist(), bool(committed), event.tolist())
                    for elapsed, timestep, valid, committed, event in zip(
                        np.asarray(trace.elapsed)[used], np.asarray(trace.timestep)[used],
                        np.asarray(trace.proposal_valid)[used], np.asarray(trace.accepted)[used],
                        np.asarray(trace.event)[used])]
                print(f"physical attempts (elapsed, timestep, valid, accepted, events): {attempts}",
                      file=sys.stderr)
            return proposed, False
        retried = np.asarray(trace.used) & ~np.asarray(trace.accepted)
        if np.any(retried):
            rejected_steps = np.asarray(trace.timestep)[retried].tolist()
            print(f"record {int(state.records) + 1} accepted after physical "
                  f"retry; rejected timesteps (s): {rejected_steps}",
                  file=sys.stderr)
        return proposed, True
    return advance


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True,
        help="versioned Cheng replay JSON configuration (full archive)")
    parser.add_argument("--stop-record", type=int, default=None,
        help="bounded smoke: stop after this many absolute replay records")
    parser.add_argument("--chunk-size", type=int, default=48,
        help="accepted-record chunk size for publication/restart")
    parser.add_argument("--checkpoint", default=None,
        help="accepted chunk checkpoint file; resumes when it already exists")
    parser.add_argument("--coupler", default="lilac", choices=("lilac",),
        help="offline LILAC calendar only in this example")
    parser.add_argument("--longwave-file", default=None,
        help="explicit provided-longwave NetCDF; required when "
             "atmosphere.longwave.policy=provided")
    parser.add_argument("--longwave-variable", default="FLDS",
        help="W/m2 longwave variable in --longwave-file (default FLDS)")
    parser.add_argument("--ctsm-parameters", default=None,
        help="pinned CTSM cold-parameter NetCDF file")
    parser.add_argument("--fates-parameters", default=None,
        help="pinned FATES parameter JSON file")
    parser.add_argument("--soil-groups", nargs=len(SOIL_GROUPS), type=int,
        choices=range(1, 6), default=SOIL_GROUPS, metavar="GROUP",
        help="archived hydraulic group (1–5) for each of the ten soil layers")
    parser.add_argument("--pft-groups", nargs=len(PFT_GROUPS),
        choices=("early", "late"), default=PFT_GROUPS, metavar="GROUP",
        help="archived group (early or late) for each of the two source PFTs")
    parser.add_argument("--fmax-column", type=int, choices=(21, 24), default=21,
        help="provisional archived fmax/slope column")
    parser.add_argument("--archive-groundwater", action="store_true",
        help="use archive slope and fdrain for deferred exponential drainage")
    parser.add_argument("--source-ordered-soil", action="store_true",
        help="solve sensible soil heat before adjusting ice in snow-free runs")
    parser.add_argument("--archive-topmodel", action="store_true",
        help="use member fmax and fover for TOPMODEL surface runoff")
    parser.add_argument("--no-native-treefall", dest="native_treefall",
        action="store_false", help="disable the native treefall transfer")
    parser.set_defaults(native_treefall=True)
    parser.add_argument("--site-area", type=float, default=None,
        help="provisional site area; default 10000 (native) or 1")
    parser.add_argument("--patch-capacity", type=int, default=None,
        help="provisional patch slots; default 3 (native) or 1")
    parser.add_argument("--history-reference", default=None,
        help="archived monthly history NetCDF for an explicit comparison")
    parser.add_argument("--history-member", type=int, default=None,
        help="required zero-based archived sfc member when --history-reference is used")
    parser.add_argument("--history-fields", type=lambda value: tuple(
        name.strip() for name in value.split(",") if name.strip()), default=None,
        help="required comma-separated archived fields (for example GPP)")
    return parser


def validate_args(parser, args):
    if args.stop_record is not None and args.stop_record < 1:
        parser.error("--stop-record must be a positive record count")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.history_reference is not None:
        if args.history_member is None:
            parser.error("--history-member is required with --history-reference")
        if not args.history_fields:
            parser.error("--history-fields is required with --history-reference")
        unknown = sorted(set(args.history_fields) - set(HISTORY_UNITS))
        if unknown:
            details = [
                f"{name} ({UNMATCHED_HISTORY_FIELDS[name]})"
                if name in UNMATCHED_HISTORY_FIELDS else name
                for name in unknown]
            parser.error("no equivalent model monthly term for archived field(s): "
                         + "; ".join(details))
    elif args.history_member is not None or args.history_fields is not None:
        parser.error("--history-member/--history-fields require --history-reference")


def run(args):
    reference = None
    if args.history_reference is not None and args.stop_record is None:
        try:
            reference = load_cheng_monthly_history(
                args.history_reference, member_index=args.history_member,
                fields=args.history_fields)
        except (KeyError, ValueError, OSError) as error:
            raise SystemExit(f"history reference selection failed: {error}") from error
    config = load_config(args.config)
    inputs = build_replay_inputs(config)
    if not inputs.cycles:
        raise SystemExit(
            "run_cheng_experiment requires the complete 2003-2016 forcing "
            "archive; omit paths.forcing_files in the configuration")
    longwave, longwave_time = load_replay_longwave(inputs, args)
    prepared = inputs.prepare(longwave=longwave, longwave_time=longwave_time)
    total = len(inputs.cycles) * inputs.forcing.time.size
    if args.stop_record is not None and args.stop_record > total:
        raise SystemExit(
            f"--stop-record {args.stop_record} exceeds the {total}-record schedule")
    update_period = int(inputs.forcing.metadata["record_seconds"])
    settings = make_settings(args)
    print(json.dumps({"provisional_inputs": provisional_inputs(
        inputs, settings, args)}, indent=2, allow_nan=False), flush=True)

    cold = build_native_cold_start(inputs, prepared, settings, update_period)
    if not bool(cold.model.valid):
        raise SystemExit("native cold start was rejected")
    step, site_area = build_replay_step(
        inputs, prepared, settings, cold, native_treefall=args.native_treefall,
        archive_topmodel=args.archive_topmodel, source_ordered_soil=args.source_ordered_soil)
    configuration = checkpoint_configuration(inputs, settings, args, cold, prepared)

    initial = ReplayCheckpoint(
        cold.model.checkpoint, None, jnp.array(0, jnp.int32))
    checkpoint = None if args.checkpoint is None else Path(args.checkpoint)
    if checkpoint is not None and checkpoint.is_file():
        initial = load_replay_checkpoint(
            checkpoint, cold.model.checkpoint, configuration)
        print(f"resuming from record {int(initial.records)}: {checkpoint}",
              flush=True)

    def publish(state):
        if checkpoint is not None:
            save_checkpoint(checkpoint, state, configuration)
        print(f"accepted {int(state.records)} records", flush=True)

    def publish_cycle(cycle, state):
        if checkpoint is not None:
            boundary = checkpoint.with_name(
                f"{checkpoint.stem}.cycle{cycle.index}{checkpoint.suffix}")
            save_checkpoint(boundary, state, configuration)
        print(f"cycle {cycle.index} {cycle.phase} accepted "
              f"{int(state.records)} records", flush=True)

    state, complete = run_cheng_experiment(
        inputs, prepared, initial, advance_record(step), evaluation_bounds(),
        history_template(), chunk_size=args.chunk_size, coupler=args.coupler,
        stop_record=args.stop_record, on_chunk=publish, on_cycle=publish_cycle)
    if not complete:
        message = "replay stopped on a rejected record"
        if checkpoint is not None:
            rejected = int(state.records) + 1
            diagnostic = checkpoint.with_name(
                f"{checkpoint.stem}.before-record-{rejected}{checkpoint.suffix}")
            save_checkpoint(diagnostic, state, configuration)
            message += f"; saved the preceding accepted state to {diagnostic}"
        raise SystemExit(message)
    if checkpoint is not None:
        save_checkpoint(checkpoint, state, configuration)
    print(f"accepted {int(state.records)} records for site area {site_area}", flush=True)

    if args.history_reference is not None:
        if args.stop_record is not None:
            print("bounded smoke: archive comparison requires the complete run",
                  flush=True)
        elif state.monthly is None:
            raise SystemExit("no evaluation monthly ledger was attached")
        else:
            units = {name: HISTORY_UNITS[name] for name in args.history_fields}
            differences = compare_cheng_monthly_history(
                reference, state.monthly, units)
            summary = {name: float(np.max(np.abs(value)))
                       for name, value in differences.items()}
            print(json.dumps({"monthly_differences": summary,
                              "units": units}, indent=2), flush=True)
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
