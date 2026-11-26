"""Norman radiation -> mapped cohort leaves -> patch leaf carbon/conductance."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..biogeophys.canopy_profiles import map_canopy_layers
from ..biogeophys.photosynthesis import LeafInputs
from ..radiation.norman import NormanInputs, NormanOutput, norman_radiation
from ..radiation.shortwave import ShortwaveFluxes, apply_shortwave
from .prescribed_canopy import PrescribedCanopyOutput, solve_prescribed_canopy


class RadiationCanopyOutput(NamedTuple):
    radiation: NormanOutput
    shortwave: ShortwaveFluxes
    canopy: PrescribedCanopyOutput
    valid: jax.Array


def solve_norman_canopy(radiation_inputs: NormanInputs, direct_shortwave,
                         diffuse_shortwave, leaf_inputs: LeafInputs,
                         canopy_index, pft_index, respiration, crown_area,
                         plant_density, boundary_resistance, pressure,
                         leaf_temperature, maintenance_factor=1., *,
                         cohort_active=True, cohort_nleaf=None, **leaf_options):
    """Evaluate radiation and leaf fluxes at prescribed structure/temperature.

    LeafInputs contains cohort-specific capacities and environment, broadcast
    to (..., cohort, leaf, sunshade); PAR is replaced by the radiation result.
    Respiration is per (..., cohort, leaf). Cohort indices are zero-based.
    cohort_nleaf optionally limits each cohort to a prefix of the PFT's nrad;
    invalid counts are flagged, never silently accepted as a truncated canopy.
    Plant-hydraulic and mixed-static-option PFT batches remain unsupported.
    """
    radiation = norman_radiation(radiation_inputs)
    shortwave = apply_shortwave(radiation_inputs,radiation,direct_shortwave,diffuse_shortwave)
    def gather(table):
        return map_canopy_layers(table,canopy_index,pft_index,active=cohort_active)
    def sunshade(table):
        return jnp.stack([gather(table[...,i]).values for i in range(2)],axis=-1)
    fraction = gather(radiation.sunlit_fraction)
    group_counts = gather(radiation_inputs.nrad[...,None]).values[...,0]
    counts = group_counts if cohort_nleaf is None else jnp.asarray(cohort_nleaf)
    if not jnp.issubdtype(counts.dtype,jnp.integer):
        raise ValueError('cohort_nleaf must have integer dtype')
    present = jnp.broadcast_to(jnp.asarray(cohort_active,dtype=bool),fraction.valid.shape)
    count_valid = ~present | ((counts>=0)&(counts<=group_counts))
    active = present[...,None] & (jnp.arange(radiation_inputs.exposed_lai.shape[-1])<counts[...,None])
    counted = jnp.arange(radiation_inputs.exposed_lai.shape[-1])<radiation_inputs.nrad[...,None]
    lai = gather(jnp.where(counted,radiation_inputs.exposed_lai,0.)).values
    canopy = solve_prescribed_canopy(
        leaf_inputs._replace(par=sunshade(shortwave.leaf_par)),fraction.values,
        sunshade(shortwave.leaf_area),lai,respiration,crown_area,plant_density,
        boundary_resistance,pressure,leaf_temperature,maintenance_factor,
        active=active,mapping_valid=fraction.valid & count_valid,**leaf_options)
    return RadiationCanopyOutput(radiation,shortwave,canopy,shortwave.valid & canopy.converged)
