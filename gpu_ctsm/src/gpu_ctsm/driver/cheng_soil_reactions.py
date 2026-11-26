"""Build the Panama CENTURY and split-N reaction boundary."""
from typing import NamedTuple

import jax.numpy as jnp

from ..biogeochem.decomposition_scalars import decomposition_soil_potential
from ..biogeochem.nitrification import MethaneOxygen, NitrogenGasSoil
from .soil_reactions import SoilReactionForcing, SoilReactionParameters


class ChengSoilReactions(NamedTuple):
    forcing: SoilReactionForcing
    parameters: SoilReactionParameters


def cheng_soil_reactions(cold_column, member, defaults, *, carbon_litter,
        nitrogen_litter, ammonium_import, nitrate_import):
    """Use the cold physical state and explicit external C/N inputs.

    The coupled driver replaces dynamic physical fields with its accepted
    pre-drainage snapshot and replaces oxygen with the previous gas state.
    Texture, field capacity and bulk density remain fixed across records.
    """
    bgc = cold_column.biogeochemistry
    n = bgc.soil.pools.carbon.shape[0]
    if (jnp.shape(carbon_litter) != (3, n) or jnp.shape(nitrogen_litter) != (3, n)
            or jnp.shape(ammonium_import) != (n,) or jnp.shape(nitrate_import) != (n,)):
        raise ValueError("litter and imports must cover every decomposition layer")

    grid = cold_column.column.grid
    sand = cold_column.column.sand_percent[:n]
    organic = cold_column.column.organic_density[:n]
    texture = defaults.texture
    liquid, ice = cold_column.land.land.soil.liquid[:n], cold_column.land.land.soil.ice[:n]
    porosity, conductivity, suction, exponent = (x[:n] for x in member.hydraulics)
    depth, thickness = grid.centers[:n], grid.thickness[:n]
    # SoilStateInitTimeConstMod computes watfc at conductivity 0.1 mm/day.
    field_capacity = porosity * (.1 / (86400. * conductivity))**(1. / (2. * exponent + 3.))
    # Native bulk density uses Cosby table 5 mineral porosity before mixing.
    density = (1. - (.489 - .00126 * sand)) * texture.particle_density
    potential = decomposition_soil_potential(liquid, thickness, porosity, suction, exponent)
    soil = NitrogenGasSoil(cold_column.land.land.soil.temperature[:n],
        porosity, field_capacity, exponent, organic, potential.value,
        (liquid / 1000. + ice / 917.) / thickness, liquid, thickness, density)
    gas = bgc.gas.gas
    oxygen = MethaneOxygen(gas.oxygen.unsaturated_demand[:n],
        gas.column.unsaturated.oxygen[:n])
    forcing = SoilReactionForcing(soil, oxygen, depth, carbon_litter, nitrogen_litter,
        ammonium_import, nitrate_import, gas.oxygen.unsaturated_stress[:n])
    return ChengSoilReactions(forcing, defaults.reactions.bind(sand))
