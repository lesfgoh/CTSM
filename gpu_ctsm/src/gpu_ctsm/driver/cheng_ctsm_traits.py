"""Selected native cold-start constants from a pinned CTSM parameter dataset."""
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..biogeochem.decomposition_nitrogen import NitrogenCompetitionWeights
from ..biogeochem.decomposition_scalars import DecompositionScalarParameters
from ..biogeochem.methane_diffusion import GasDiffusionParameters
from ..biogeochem.methane_exchange import AerenchymaParameters
from ..biogeochem.methane_oxidation import MethaneOxidationParameters
from ..biogeochem.methane_production import MethaneProductionParameters
from ..biogeochem.nitrification import AnaerobicParameters, NitrogenGasParameters
from ..io.forcing import _values
from ..biogeochem.organic_transport import OrganicMixingParameters
from ..biogeophys.perched_drainage import PerchedDrainageParameters
from .cheng_soil_grid import SoilTextureConstants
from .methane_zone import MethaneZoneParameters
from .non_aquifer_drainage import NonAquiferParameters
from .soil_reactions import SoilReactionParameters


class CTSMDrainageTraits(NamedTuple):
    baseflow_scalar: float
    perched_scalar: float
    exponent: float
    minimum_yield: float
    ice_exponent: float

    def bind(self, *, bedrock_layer, slope_degrees):
        """Apply the native topographic slope floor to both drainage stages."""
        if not np.isfinite(slope_degrees) or not 0. <= slope_degrees < 90.:
            raise ValueError("drainage slope must be a finite surface angle in degrees")
        slope = max(.2, slope_degrees)
        return (NonAquiferParameters(bedrock_layer, slope, self.baseflow_scalar,
            self.exponent, self.minimum_yield, self.ice_exponent, 0., .01),
            PerchedDrainageParameters(slope, self.perched_scalar, self.minimum_yield))


class CTSMReactionTraits(NamedTuple):
    scalars: DecompositionScalarParameters
    lifetime_years: np.ndarray
    respiration_fractions: np.ndarray
    gas: NitrogenGasParameters
    anoxia: AnaerobicParameters
    competition: NitrogenCompetitionWeights
    som_cn_ratio: np.ndarray

    def bind(self, sand_percent):
        """Bind the pinned CENTURY and split-N parameters to model soil layers."""
        return SoilReactionParameters(self.scalars, self.lifetime_years,
            self.respiration_fractions, sand_percent, self.gas, self.anoxia,
            self.competition, self.som_cn_ratio, 365.)


class CTSMMethaneTraits(NamedTuple):
    zone: MethaneZoneParameters
    saturation_threshold: float
    runoff_timescale: float
    high_latitude_factor: float
    surface_redox_timescale: float
    atmospheric_ch4: float
    nongrass_porosity_ratio: float

    def atmosphere(self, forcing):
        """Native partial-pressure to molar-concentration conversion."""
        return jnp.stack((self.atmospheric_ch4 * forcing.pressure,
            forcing.oxygen_partial_pressure), axis=-1) / (8.314462618 * forcing.temperature[..., None])


class CTSMColdTraits(NamedTuple):
    texture: SoilTextureConstants
    carbon_stock: np.ndarray
    cn_ratio: np.ndarray
    stock_depth: float
    source_sha256: str
    drainage: CTSMDrainageTraits
    reactions: CTSMReactionTraits
    organic_mixing: OrganicMixingParameters
    soluble_nitrate_fraction: float
    methane: CTSMMethaneTraits


def read_ctsm_cold_traits(path):
    """Load native thermal and six-pool CENTURY parameters, preserving identity."""
    from netCDF4 import Dataset

    path = Path(path)
    raw = path.read_bytes()
    with Dataset(path.name, memory=raw) as dataset:
        def scalar(name):
            values = _values(dataset[name], name)
            if values.size != 1:
                raise ValueError(f"{name}: expected a scalar CTSM parameter")
            return float(values.item())

        texture = SoilTextureConstants(*(scalar(name) for name in (
            "tkd_sand", "tkd_clay", "tkd_om", "tkm_om", "pd",
            "csol_sand", "csol_clay", "csol_om", "organic_max", "om_frac_sf")))
        # The input can include trailing CWD or unused fill slots. The
        # selected FATES CENTURY cascade represents only the first six.
        stock = dataset["bgc_initial_Cstocks"][:6]
        if (stock.shape != (6,) or np.any(np.ma.getmaskarray(stock))
                or not np.all(np.isfinite(stock) & (stock >= 0.))):
            raise ValueError("expected six finite nonnegative CENTURY cold stocks")
        cn = np.array([90., 90., 90., *(scalar(f"bgc_cn_s{i}") for i in (1, 2, 3))])
        depth = scalar("bgc_initial_Cstocks_depth")
        drainage = CTSMDrainageTraits(*(scalar(name) for name in (
            "baseflow_scalar", "perched_baseflow_scalar", "n_baseflow",
            "aq_sp_yield_min", "e_ice")))
        scalars = DecompositionScalarParameters(*(scalar(name) for name in (
            "q10_hr", "froz_q10", "minpsi_hr", "maxpsi_hr",
            "decomp_depth_efolding", "mino2lim")))
        lifetime = np.array([scalar(f"bgc_tau_{pool}") for pool in
            ("l1", "l2_l3", "l2_l3", "s1", "s2", "s3")])
        fractions = np.array([scalar(f"bgc_rf_{path}") for path in
            ("l1s1", "l2s1", "l3s2", "s2s1", "s2s3", "s3s1")])
        gas = NitrogenGasParameters(*(scalar(name) for name in (
            "k_nitr_max_perday", "denitrif_respiration_coefficient",
            "denitrif_respiration_exponent", "denitrif_nitrateconc_coefficient",
            "denitrif_nitrateconc_exponent")))
        anoxia = AnaerobicParameters(*(scalar(name) for name in (
            "surface_tension_water", "rij_kro_a", "rij_kro_alpha", "rij_kro_beta",
            "rij_kro_gamma", "rij_kro_delta", "om_frac_sf", "organic_max")))
        competition = NitrogenCompetitionWeights(*(scalar(f"compet_{name}") for name in (
            "plant_nh4", "decomp_nh4", "nit", "plant_no3", "decomp_no3", "denit")))
        reactions = CTSMReactionTraits(scalars, lifetime, fractions, gas, anoxia,
            competition, cn[3:])
        mixing = OrganicMixingParameters(*(scalar(name) for name in (
            "som_diffus", "cryoturb_diffusion_k", "max_altdepth_cryoturbation")))
        soluble_nitrate = scalar("sf_no3")
        production = MethaneProductionParameters(*(scalar(name) for name in (
            "q10ch4", "q10ch4base", "f_ch4", "cnscalefactor",
            "mino2lim", "oxinhib", "pHmin", "pHmax")))
        oxidation = MethaneOxidationParameters(*(scalar(name) for name in (
            "vmax_ch4_oxid", "k_m", "q10_ch4oxid", "smp_crit",
            "k_m_o2", "k_m_unsat", "vmax_oxid_unsat")))
        aerenchyma = AerenchymaParameters(*(scalar(name) for name in (
            "unsat_aere_ratio", "porosmin", "scale_factor_aere", "rob")))
        diffusion = GasDiffusionParameters(*(scalar(name) for name in (
            "satpow", "scale_factor_gasdiff", "scale_factor_liqdiff",
            "organic_max", "om_frac_sf")))
        zone = MethaneZoneParameters(production, oxidation, aerenchyma, diffusion,
            scalar("vgc_max"), 86400. * scalar("redoxlag_vertical"))
        methane = CTSMMethaneTraits(zone, scalar("f_sat"), 86400. * scalar("qflxlagd"),
            scalar("highlatfact"), 86400. * scalar("redoxlag"), scalar("atmch4"),
            scalar("nongrassporosratio"))
    return CTSMColdTraits(texture, np.asarray(stock, dtype=np.float64), cn, depth,
        sha256(raw).hexdigest(), drainage, reactions, mixing, soluble_nitrate, methane)
