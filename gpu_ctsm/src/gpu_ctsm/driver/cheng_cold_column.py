"""Assemble a Panama cold physical column and its CENTURY/methane state."""
from typing import NamedTuple

import jax.numpy as jnp

from ..biogeophys.soil_thermal import SoilThermalParameters
from ..state.evolving_land import EvolvingLandState
from .cheng_cold_biogeochemistry import cold_start_biogeochemistry
from .cheng_cold_land import cold_start_land
from .cheng_cold_soil import cold_start_soil
from .cheng_soil_grid import ChengSoilColumn, cheng_soil_column, cheng_soil_thermal
from .soil_methane import SoilMethaneCheckpoint


class ChengColdColumn(NamedTuple):
    column: ChengSoilColumn
    thermal: SoilThermalParameters
    land: EvolvingLandState
    biogeochemistry: SoilMethaneCheckpoint


def build_cheng_cold_column(site, member, defaults, *, bedrock_layer,
        decomposition_layers, cohort_capacity, aquifer_temperature,
        organic_fraction_squared, use_aquifer_layer=False):
    """Initialize the selected natural FATES column.

    Member hydraulic parameters cover the model soil prefix. The thermal
    mixture uses member porosity on that prefix. The bedrock material
    properties are applied by the heat solver, independently of this mixture.
    The aquifer temperature is explicit for the JAX storage interface.
    """
    porosity = jnp.asarray(member.hydraulics.porosity)
    if porosity.ndim != 1:
        raise ValueError("one member porosity value per hydrologic layer required")
    hydrologic_layers = porosity.size
    if (not isinstance(bedrock_layer, int) or not 1 <= bedrock_layer <= hydrologic_layers
            or not isinstance(decomposition_layers, int)
            or not 1 <= decomposition_layers <= hydrologic_layers):
        raise ValueError("bedrock and decomposition depths must fit the soil prefix")
    column = cheng_soil_column(site, hydrologic_layers=hydrologic_layers)
    grid = column.grid
    thermal_porosity = jnp.pad(porosity, (0, grid.centers.size - hydrologic_layers), mode="edge")
    thermal = cheng_soil_thermal(column, thermal_porosity, defaults.texture,
        organic_fraction_squared=organic_fraction_squared)

    # clm_varcon baseline and SoilHydrologyType%InitCold non-aquifer zwt.
    soil = cold_start_soil(grid, thermal_porosity, nlevsoi=hydrologic_layers,
        nbedrock=bedrock_layer, use_bedrock=True, use_fates=True,
        use_aquifer_layer=use_aquifer_layer,
        aquifer_water_baseline=5000., aquifer_temperature=aquifer_temperature,
        water_table_depth=None if use_aquifer_layer else grid.interfaces[bedrock_layer])
    land = cold_start_land(soil, cohort_capacity=cohort_capacity,
        pft_capacity=member.vcmax25.size)
    biogeochemistry = cold_start_biogeochemistry(grid.centers[:decomposition_layers],
        defaults.carbon_stock, defaults.cn_ratio, defaults.stock_depth,
        decomposition_layers=decomposition_layers, physical_layers=hydrologic_layers)
    return ChengColdColumn(column, thermal, land, biogeochemistry)
