"""Read explicitly selected cold-start PFT traits from a pinned FATES file."""
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..biogeochem.allometry import HeightParameters, LeafParameters
from ..biogeochem.growth import GrowthAllometry, ReproductionParameters
from ..biogeochem.mortality import MortalityParameters
from ..biogeochem.turnover import TurnoverParameters
from ..biogeochem.woody_allometry import WoodyParameters
from ..biogeophys.vegetation_geometry import CrownParameters


class FatesSeedTraits(NamedTuple):
    decay: np.ndarray
    germination: np.ndarray
    supplement: np.ndarray
    storage_fraction: np.ndarray
    leaf_chemistry: np.ndarray
    root_chemistry: np.ndarray
    fuel_fraction: np.ndarray


class FatesTreefallTraits(NamedTuple):
    disturbance_fraction: float
    understory_death: float


class FatesColdTraits(NamedTuple):
    pft_names: tuple[str, ...]
    density: np.ndarray
    minimum_height: np.ndarray
    seed: np.ndarray
    source_sha256: str
    allometry: GrowthAllometry
    crown: CrownParameters
    modes: dict[str, int]
    turnover: TurnoverParameters
    mortality: MortalityParameters
    reproduction: ReproductionParameters
    seeds: FatesSeedTraits
    treefall: FatesTreefallTraits


def read_fates_cold_traits(path, pft_names, *, member=None):
    """Select FATES source rows in model PFT order and retain file identity.

    Names are explicit because default PFT labels do not establish the two
    archived successional types. One pinned default PFT may be used as the
    basis for more than one model PFT before member overrides are applied.
    """
    raw = Path(path).read_bytes()
    params = json.loads(raw)["parameters"]
    source_names = params["fates_pftname"]["data"]
    if len(set(source_names)) != len(source_names):
        raise ValueError("FATES source PFT names must be unique")
    pft_names = tuple(pft_names)
    if not pft_names or any(name not in source_names for name in pft_names):
        raise ValueError("select known FATES PFT names in model order")
    indices = [source_names.index(name) for name in pft_names]

    def selected(name):
        field = params[name]
        values = np.asarray(field["data"], dtype=np.float64)
        if field["dims"] != ["fates_pft"] or values.shape != (len(source_names),):
            raise ValueError(f"{name} must have exactly one source PFT axis")
        return values[indices]

    density = selected("fates_recruit_init_density")
    height = selected("fates_recruit_height_min")
    seed = selected("fates_recruit_init_seed")
    if not (np.all(np.isfinite(density) & (density >= 0.))
            and np.all(np.isfinite(height) & (height > 0.))
            and np.all(np.isfinite(seed) & (seed >= 0.))):
        raise ValueError("invalid selected FATES cold cohort traits")
    mode_fields = {"height_mode": "hmode", "leaf_mode": "lmode",
        "wood_mode": "amode", "sapwood_mode": "smode", "root_mode": "fmode",
        "storage_mode": "stmode"}
    modes = {}
    for mode, field in mode_fields.items():
        values = selected(f"fates_allom_{field}")
        if not np.all(np.isfinite(values) & (values == values[0]) & (values == np.floor(values))):
            raise ValueError(f"selected PFTs require a shared integer {mode}")
        modes[mode] = int(values[0])

    def allom(*names):
        return [selected(f"fates_allom_{name}") for name in names]

    maximum, = allom("dbh_maxheight")
    wood_density = selected("fates_wood_density") if member is None else member.wood_density
    sla = selected("fates_leaf_slatop") if member is None else member.specific_leaf_area
    if np.shape(wood_density) != height.shape or np.shape(sla) != height.shape:
        raise ValueError("member trait axes must match selected FATES PFTs")
    fractions = np.asarray(params["fates_frag_cwd_frac"]["data"], dtype=np.float64)
    if (fractions.shape != (4,) or not np.all(np.isfinite(fractions) & (fractions >= 0.))
            or abs(fractions.sum() - 1.) > 1.e-5):
        raise ValueError("expected four normalized FATES fuel fractions")
    fractions[np.argmax(fractions)] += 1. - fractions.sum()
    aboveground, intercept, slope = allom("agb_frac", "la_per_sa_int", "la_per_sa_slp")
    woody = WoodyParameters(*allom("agb1", "agb2", "agb3", "agb4"),
        aboveground, fractions[:3].sum(), intercept, slope)
    allometry = GrowthAllometry(HeightParameters(*allom("d2h1", "d2h2", "d2h3"), maximum),
        LeafParameters(*allom("d2bl1", "d2bl2", "d2bl3"), wood_density,
            selected("fates_c2b"), sla, maximum),
        woody, 1., 0., 1., 1., 1., selected("fates_allom_l2fr"),
        selected("fates_alloc_storage_cushion"))
    crown = CrownParameters(*allom("d2ca_coefficient_min", "d2ca_coefficient_max",
        "blca_expnt_diff", "h2cd1", "h2cd2"))
    def leaf_lifetime(name):
        field = params[f"fates_turnover_leaf_{name}"]
        values = np.asarray(field["data"], dtype=np.float64)
        if (field["dims"] != ["fates_leafage_class", "fates_pft"]
                or values.ndim != 2 or values.shape[1] != len(source_names)):
            raise ValueError("expected FATES leaf-age and PFT lifetime axes")
        result = values[:, indices].T
        if member is not None:
            result = np.broadcast_to(member.leaf_root_lifetime_years[:, None], result.shape)
        return result

    root_lifetime = (selected("fates_turnover_fnrt") if member is None
        else member.leaf_root_lifetime_years)
    turnover = TurnoverParameters(selected("fates_turnover_branch"), root_lifetime,
        leaf_lifetime("canopy"), leaf_lifetime("ustory"),
        selected("fates_turnover_senleaf_fdrought"))
    background = (selected("fates_mort_bmort") if member is None
        else member.background_mortality)
    def senescence(tissue):
        rate = selected(f"fates_mort_r_{tissue}_senescence")
        inflection = selected(f"fates_mort_ip_{tissue}_senescence")
        # The native JSON null represents an unset parameter. The mortality
        # branch is disabled by its inflection sentinel, regardless of rate.
        disabled = np.isnan(inflection) | (inflection >= 9.9e32)
        if np.any(~disabled & ~np.isfinite(rate)):
            raise ValueError(f"enabled {tissue} senescence requires a finite rate")
        return np.where(disabled, 0., rate), np.where(disabled, 9.9e32, inflection)

    mortality = MortalityParameters(background, *(selected(f"fates_mort_{name}") for name in (
        "scalar_hydrfailure", "hf_sm_threshold", "scalar_cstarvation",
        "upthresh_cstarvation", "scalar_coldstress", "freezetol")),
        *senescence("size"), *senescence("age"))
    reproduction = ReproductionParameters(*(selected(f"fates_{name}") for name in (
        "recruit_seed_alloc", "recruit_seed_alloc_mature", "recruit_seed_dbh_repro_threshold",
        "trs_repro_alloc_a", "trs_repro_alloc_b")))
    def chemistry(tissue):
        return np.stack([selected(f"fates_frag_{tissue}_{suffix}")
            for suffix in ("flab", "fcel", "flig")], axis=-1)

    seeds = FatesSeedTraits(selected("fates_frag_seed_decay_rate"),
        selected("fates_recruit_seed_germination_rate"),
        selected("fates_recruit_seed_supplement"), selected("fates_allom_frbstor_repro"),
        chemistry("leaf"), chemistry("fnrt"), fractions)
    fall = []
    for name in ("fates_mort_disturb_frac", "fates_mort_understorey_death"):
        field = params[name]
        values = np.asarray(field["data"], dtype=np.float64)
        if field["dims"] != ["scalar"] or values.shape != (1,) or not 0. <= values[0] <= 1.:
            raise ValueError(f"{name} must be one fraction in [0, 1]")
        fall.append(float(values[0]))
    return FatesColdTraits(pft_names, density, height, seed,
        hashlib.sha256(raw).hexdigest(), allometry, crown, modes, turnover, mortality, reproduction,
        seeds, FatesTreefallTraits(*fall))


class FatesCohortTraits(NamedTuple):
    allometry: GrowthAllometry
    crown: CrownParameters
    turnover: TurnoverParameters
    mortality: MortalityParameters
    reproduction: ReproductionParameters
    valid: object


def map_fates_cold_traits(traits, cohorts):
    """Map pinned PFT traits into the current, potentially changed cohort slots."""
    import jax
    import jax.numpy as jnp

    from ..biogeophys.root_profiles import map_pft

    count = len(traits.pft_names)

    def gather(values, trailing_axes=0):
        values = jnp.asarray(values)
        if values.ndim == 0:
            values = jnp.broadcast_to(values, (count,))
        return map_pft(values, cohorts.pft, trailing_axes=trailing_axes,
            active=cohorts.active).values

    turnover = traits.turnover
    turnover = TurnoverParameters(gather(turnover.branch_lifetime),
        gather(turnover.root_lifetime), gather(turnover.leaf_lifetime, 1),
        gather(turnover.understory_leaf_lifetime, 1), gather(turnover.drought_lifetime_factor))
    valid = jnp.all(~cohorts.active | ((cohorts.pft >= 0) & (cohorts.pft < count)))
    return FatesCohortTraits(jax.tree.map(gather, traits.allometry),
        jax.tree.map(gather, traits.crown), turnover,
        jax.tree.map(gather, traits.mortality), jax.tree.map(gather, traits.reproduction), valid)


def cheng_fusion_geometry(current, donor, fused, traits, spread, crown_reduction):
    """Use native crown-area and number conserving geometry for woody Panama PFTs."""
    import jax
    import jax.numpy as jnp

    from ..demography.fusion_geometry import fuse_geometry

    batched = current._replace(pft=jnp.atleast_1d(current.pft),
                               active=jnp.atleast_1d(current.active))
    params = map_fates_cold_traits(traits, batched)
    allometry = jax.tree.map(lambda x: x[0], params.allometry)
    crown = jax.tree.map(lambda x: x[0], params.crown)
    phenology = current.plants.phenology
    geometry = fuse_geometry(current.plants.diameter, current.number,
        donor.plants.diameter, donor.number, allometry.height, allometry.leaf,
        crown, allometry.woody, spread, crown_reduction,
        fused.plants.carbon.structural, fused.canopy_trim, phenology.leaf_elongation,
        phenology.stem_elongation, woody=True, height_mode=traits.modes["height_mode"],
        leaf_mode=traits.modes["leaf_mode"], wood_mode=traits.modes["wood_mode"],
        sapwood_mode=traits.modes["sapwood_mode"])
    return geometry._replace(valid=geometry.valid & params.valid)


def map_fates_seed_litter(traits, cohorts, *, woody, external_import,
        dispersal_fraction, disturbance_fraction):
    """Bind daily seed and litter arrays, retaining explicit disturbance inputs."""
    import jax.numpy as jnp

    from ..biogeophys.root_profiles import map_pft
    from ..state.litter import TissueLitterParameters
    from .source_demography import SourceSeedParameters

    data = traits.seeds
    count = len(traits.pft_names)
    if any(jnp.shape(value) != (count,) for value in
            (woody, external_import, dispersal_fraction)):
        raise ValueError("explicit woody, seed import and dispersal PFT vectors required")

    def gather(values, axes=0):
        return map_pft(values, cohorts.pft, trailing_axes=axes,
            active=cohorts.active).values

    tissue = TissueLitterParameters(gather(woody),
        gather(traits.allometry.woody.aboveground_fraction),
        gather(data.leaf_chemistry, 1), gather(data.root_chemistry, 1),
        jnp.broadcast_to(data.fuel_fraction, cohorts.active.shape + (4,)))
    seeds = SourceSeedParameters(data.decay, data.germination, data.leaf_chemistry,
        gather(data.storage_fraction), data.supplement, external_import,
        dispersal_fraction, disturbance_fraction)
    return seeds, tissue
