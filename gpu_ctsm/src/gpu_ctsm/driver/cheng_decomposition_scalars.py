"""Source CENTURY decomposition scalars for the Panama daily FATES path.

``FatesSoilBGCFluxMod`` receives ``t_scalar_sisl`` and ``w_scalar_sisl`` from
the HLM ``SoilBiogeochemDecompCascadeBGCMod:decomp_rate_constants_bgc`` call in
``EcosystemDynamicsPreDrainage`` (``CNDriverMod``) and stores the pair; the
``clm_fates%dynamics_driv`` call later in the record reads the stored values
(``clmfates_interfaceMod``). The pair therefore comes from the accepted
pre-drainage soil snapshot, not the post-drainage endpoint. FATES uses
``min(1,max(0,t*w))`` as the CWD fragmentation scaler. Its
``FluxIntoLitterPools`` routine independently builds the normalized
``surface_prof`` exponential used for aboveground and seed surface additions.
This module binds both producers so the standalone replay no longer passes
unit scalars or a uniform profile.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..biogeochem.decomposition_scalars import (
    SURFACE_PROFILE_EXPONENT,
    decomposition_soil_potential,
    surface_decomposition_profile,
    vertical_decomposition_scalars,
)


class ChengDecompositionInputs(NamedTuple):
    surface_profile: jax.Array  # normalized mass fractions, decomposition layer
    temperature_scalar: jax.Array  # HLM t_scalar_sisl, uncapped Q10 response
    moisture_scalar: jax.Array  # HLM w_scalar_sisl, uncapped log response
    valid: jax.Array


def cheng_decomposition_inputs(soil, hydraulics, grid, parameters, *,
        decomposition_layers, temperature_mode='q10', normalize_q10=True,
        anoxia=False, oxygen_stress=None):
    """Build source decomposition inputs from an accepted pre-drainage column.

    ``soil`` is the source pre-drainage soil snapshot at the record boundary,
    the same state the soil reaction stage maps into its reaction forcing
    (``soil_gas_boundary`` uses ``water.pre_drainage``). Layer masses are in
    kg/m2 and temperature in K. ``hydraulics`` supplies member porosity,
    saturated suction in mm and the Clapp-Hornberger exponent; ``grid`` supplies
    decomposition-layer thickness and centre depth. The first
    ``decomposition_layers`` entries are the active CENTURY prefix.

    ``decomposition_soil_potential`` reproduces the HLM ``soilpsi`` producer.
    ``vertical_decomposition_scalars`` reproduces ``decomp_rate_constants_bgc``
    for ``nlevdecomp>1``, including the pinned Q10 normalization to the CENTURY
    response at 15 C. Their temperature and moisture outputs are the source
    FATES boundary scalars; the oxygen and depth responses are separate soil
    reaction terms and are not folded into the fragmentation scalar.
    ``surface_decomposition_profile`` reproduces the FATES surface profile.
    No inactive layer is filled with invented values and no scalar is clipped
    here; the source fragmentation consumer applies its own [0,1] clip.
    """
    n = decomposition_layers
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError('positive integer decomposition layer capacity required')
    thickness = jnp.asarray(grid.thickness)[..., :n]
    depth = jnp.asarray(grid.centers)[..., :n]
    liquid = jnp.asarray(soil.liquid)[..., :n]
    temperature = jnp.asarray(soil.temperature)[..., :n]
    porosity = jnp.asarray(hydraulics.porosity)[..., :n]
    suction = jnp.asarray(hydraulics.saturated_suction)[..., :n]
    exponent = jnp.asarray(hydraulics.exponent)[..., :n]
    if any(value.shape[-1:] != (n,) for value in
            (thickness, depth, liquid, temperature, porosity, suction, exponent)):
        raise ValueError('physical state, grid and hydraulics must cover every decomposition layer')

    potential = decomposition_soil_potential(
        liquid, thickness, porosity, suction, exponent)
    scalars = vertical_decomposition_scalars(
        temperature, potential.value, depth, parameters,
        temperature_mode=temperature_mode, normalize_q10=normalize_q10,
        use_methane=anoxia, anoxia=anoxia, oxygen_stress=oxygen_stress)
    profile = surface_decomposition_profile(
        thickness, exponent=SURFACE_PROFILE_EXPONENT)
    valid = potential.valid & scalars.valid & profile.valid
    return ChengDecompositionInputs(
        profile.value, scalars.temperature, scalars.moisture, valid)
