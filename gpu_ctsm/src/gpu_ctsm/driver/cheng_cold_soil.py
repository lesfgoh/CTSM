"""Pinned CTSM natural-vegetation soil cold start (CTSM f302090ba).

Reproduced native branches
--------------------------
* ``WaterStateType.F90:413-479``: istsoil volumetric water, effective
  ``nbedrock``, saturation cap, and the per-layer phase split.
* ``WaterStateType.F90:546-573``: initial natural-column aquifer water.
* ``SoilHydrologyType.F90:276``: water-table depth with an aquifer layer.
* ``TemperatureType.F90:785``: natural-vegetation ``t_soisno = 272 K``.

Snow, surface water and FATES state are outside this soil-only module.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..biogeophys.phase_change import FREEZING
from ..biogeophys.soil_grid import SoilGrid
from ..state.hydrology import AquiferState
from ..state.soil import SoilState


# clm_varcon denh2o/denice; the driver uses the same values in its thermal
# and water-volume formulas.
DENH2O = 1000.0  # kg/m3
DENICE = 917.0  # kg/m3
SHR_CONST_TKFRZ = FREEZING  # K, 273.15

# TemperatureType.F90:785, the natural soil default.
NATIVE_SOIL_TEMPERATURE = 272.0  # K

# WaterStateType.F90:424-427.
FATES_COLD_VOLUMETRIC_FRACTION = 0.75
NON_FATES_COLD_VOLUMETRIC_FRACTION = 0.15

NATURAL_VEGETATION = "natural_vegetation"


class ColdStartSoil(NamedTuple):
    """Soil state plus the source non-aquifer metadata.

    ``total_water`` is ``sum(liquid + ice)`` in kg/m2.  ``nbedrock`` is the
    effective one-based last water-bearing layer; layers at or above it carry
    zero volumetric water and mass.
    """

    soil: SoilState
    aquifer: AquiferState
    volumetric_water: jax.Array
    total_water: jax.Array
    nbedrock: int
    valid: jax.Array


def _layer_field(value, layer_count, name):
    field = jnp.asarray(value)
    if field.ndim == 0:
        field = jnp.broadcast_to(field, (layer_count,))
    if field.shape[-1] != layer_count:
        raise ValueError(f"{name} must have a trailing layer axis of length {layer_count}")
    return field.astype(jnp.result_type(field, 1.0))


def _scalar(value, name, *, minimum=None):
    array = jnp.asarray(value)
    if array.ndim != 0:
        raise ValueError(f"{name} must be scalar")
    array = array.astype(jnp.result_type(array, 1.0))
    if not bool(jnp.all(jnp.isfinite(array))):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and not bool(jnp.all(array >= minimum)):
        raise ValueError(f"{name} must be >= {minimum}")
    return array


def cold_start_soil(
    grid: SoilGrid,
    watsat,
    temperature=None,
    *,
    nlevsoi: int,
    nbedrock: int | None = None,
    use_bedrock: bool = False,
    use_fates: bool = False,
    ratio=1.0,
    landunit: str = NATURAL_VEGETATION,
    use_aquifer_layer: bool = False,
    aquifer_water_baseline,
    aquifer_temperature,
    water_table_depth=None,
) -> ColdStartSoil:
    """Return the cold-start natural soil state used by ``SoilState``.

    ``temperature`` is source ``t_soisno_col`` (K), scalar or with a trailing
    layer axis.  When omitted, all ground layers use the native 272 K default.
    Each layer is ice at ``t <= SHR_CONST_TKFRZ`` and liquid otherwise, so
    mixed profiles are valid.  ``watsat`` (porosity) may have leading batch
    axes; ``nlevsoi`` counts hydrologic layers in the full thermal grid.

    The native aquifer branch initializes natural-column storage and
    diagnoses depth. The non-aquifer branch uses the supplied baseline
    and water-table depth.
    """
    if landunit != NATURAL_VEGETATION:
        raise ValueError(
            "only the natural-vegetation (istsoil) branch is supported; "
            f"got landunit={landunit!r} (WaterStateType.F90:413-470)"
        )
    n = int(grid.centers.shape[0])
    if not isinstance(nlevsoi, int) or isinstance(nlevsoi, bool) or not 1 <= nlevsoi <= n:
        raise ValueError(f"nlevsoi must be an integer in [1, {n}]")
    if use_bedrock:
        if nbedrock is None:
            raise ValueError("nbedrock is required when use_bedrock is true")
        if not isinstance(nbedrock, int) or isinstance(nbedrock, bool) or nbedrock < 1:
            raise ValueError("nbedrock must be a positive one-based layer index")
        effective_bedrock = nbedrock if nbedrock <= nlevsoi else nlevsoi
    else:
        effective_bedrock = nlevsoi

    ratio = _scalar(ratio, "ratio", minimum=0.0)
    if not bool(ratio > 0.0):
        raise ValueError("ratio must be positive")
    baseline = _scalar(aquifer_water_baseline, "aquifer_water_baseline", minimum=0.0) * ratio
    aquifer_temperature = _scalar(
        aquifer_temperature, "aquifer_temperature", minimum=SHR_CONST_TKFRZ
    )
    if use_aquifer_layer:
        if water_table_depth is not None:
            raise ValueError("aquifer-layer cold start diagnoses water_table_depth")
        aquifer_water = 4000.0 * ratio
        water_table_depth = 25.0 + grid.interfaces[nlevsoi] - aquifer_water / 0.2 / 1000.0
    else:
        aquifer_water = baseline
    water_table_depth = _scalar(water_table_depth, "water_table_depth", minimum=0.0)

    watsat = _layer_field(watsat, n, "watsat")
    if temperature is None:
        temperature = jnp.full_like(watsat, NATIVE_SOIL_TEMPERATURE)
    else:
        temperature = _layer_field(temperature, n, "temperature")

    # WaterStateType.F90:413-472.
    water_bearing = jnp.arange(n) < effective_bedrock
    if use_fates:
        volumetric = FATES_COLD_VOLUMETRIC_FRACTION * watsat * ratio
    else:
        volumetric = jnp.ones_like(watsat) * NON_FATES_COLD_VOLUMETRIC_FRACTION * ratio
    volumetric = jnp.where(water_bearing, volumetric, 0.0)
    volumetric = jnp.minimum(volumetric, watsat * ratio)

    # WaterStateType.F90:473-479.  The 272 K default selects ice.
    frozen = temperature <= SHR_CONST_TKFRZ
    ice = jnp.where(frozen, grid.thickness * DENICE * volumetric, 0.0)
    liquid = jnp.where(frozen, 0.0, grid.thickness * DENH2O * volumetric)
    total_water = jnp.sum(liquid + ice, axis=-1)

    soil = SoilState(temperature=temperature, liquid=liquid, ice=ice)
    shape = jnp.shape(total_water)
    aquifer = AquiferState(
        water=jnp.broadcast_to(aquifer_water, shape),
        water_table_depth=jnp.broadcast_to(water_table_depth, shape),
        temperature=jnp.broadcast_to(aquifer_temperature, shape),
    )

    valid = (
        grid.valid
        & jnp.all(jnp.isfinite(watsat) & (watsat >= 0.0) & (watsat <= 1.0), axis=-1)
        & jnp.all(jnp.isfinite(temperature) & (temperature > 0.0), axis=-1)
        & jnp.all(jnp.isfinite(volumetric) & (volumetric >= 0.0), axis=-1)
        & jnp.isfinite(total_water)
        & (total_water >= 0.0)
        & jnp.isfinite(baseline)
        & (baseline >= 0.0)
        & jnp.isfinite(aquifer_temperature)
        & jnp.isfinite(water_table_depth)
    )

    return ColdStartSoil(
        soil=soil,
        aquifer=aquifer,
        volumetric_water=volumetric,
        total_water=total_water,
        nbedrock=effective_bedrock,
        valid=valid,
    )


__all__ = [
    "ColdStartSoil",
    "NATIVE_SOIL_TEMPERATURE",
    "NATURAL_VEGETATION",
    "SHR_CONST_TKFRZ",
    "cold_start_soil",
]
