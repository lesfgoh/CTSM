"""Panama thermal column and native surface-texture lookup."""
from typing import NamedTuple

import jax.numpy as jnp

from ..biogeophys.soil_grid import (
    SoilGrid, exponential_soil_grid, map_layer_properties, surface_input_interfaces,
)


class ChengSoilColumn(NamedTuple):
    grid: SoilGrid
    sand_percent: object
    clay_percent: object
    organic_density: object
    valid: object


def cheng_soil_column(site, *, hydrologic_layers):
    """Apply CTSM node-based lookup to the archived ten-layer texture.

    The full thermal column uses 15 nodes. Below the configured hydrologic
    layers, native initialization repeats the deepest mineral texture and
    uses zero organic matter. Member hydraulic groups are a separate input.
    """
    if not isinstance(hydrologic_layers, int) or not 1 <= hydrologic_layers <= 15:
        raise ValueError("hydrologic layer count must be in 1–15")
    grid = exponential_soil_grid()
    values = jnp.stack([site.soil[name] for name in ("PCT_SAND", "PCT_CLAY", "ORGANIC")])
    if values.shape != (3, 10):
        raise ValueError("the Panama texture file must have ten source layers")
    mapped = map_layer_properties(values, surface_input_interfaces(10), grid,
        method="node", deep_policy="repeat_last")
    mineral = jnp.arange(15) < hydrologic_layers
    sand = jnp.where(mineral, mapped.values[0], values[0, -1])
    clay = jnp.where(mineral, mapped.values[1], values[1, -1])
    organic = jnp.where(mineral, mapped.values[2], 0.)
    valid = (jnp.all(mapped.valid) & jnp.all(values >= 0.)
        & jnp.all((values[0] + values[1]) <= 100.)
        & jnp.all((values[0] + values[1]) > 0.))
    return ChengSoilColumn(grid, sand, clay, organic, valid)


class SoilTextureConstants(NamedTuple):
    sand_conductivity: float
    clay_conductivity: float
    dry_organic_conductivity: float
    organic_conductivity: float
    particle_density: float
    sand_heat_capacity_mj: float
    clay_heat_capacity_mj: float
    organic_heat_capacity_mj: float
    organic_max: float
    organic_fraction_scale: float


def cheng_soil_thermal(column, porosity, constants, *, organic_fraction_squared):
    """Native mineral/organic thermal mixture with explicit replay porosity.

    SoilStateInitTimeConstMod computes mineral bulk density using the
    default Cosby table 5 mineral porosity, before the organic mix. The
    conductivity exponent uses the final porosity. Supply the porosity
    corresponding to the chosen member override order.
    """
    from ..biogeophys.soil_thermal import SoilThermalParameters

    sand = column.sand_percent
    clay = column.clay_percent
    organic = column.organic_density
    porosity = jnp.asarray(porosity)
    if porosity.shape != sand.shape:
        raise ValueError("thermal porosity must cover the entire soil grid")
    if not bool(column.valid) or not bool(jnp.all((porosity > 0.) & (porosity < 1.))):
        raise ValueError("valid texture and porosity are required")
    if not all(jnp.ndim(x) == 0 and jnp.isfinite(x) and x > 0. for x in constants[:-1]):
        raise ValueError("positive finite scalar thermal constants required")

    c = constants
    scale = c.organic_fraction_scale
    if jnp.ndim(scale) != 0 or not jnp.isfinite(scale) or scale < 0.:
        raise ValueError("nonnegative finite organic fraction scale required")
    organic_fraction = jnp.minimum(c.organic_fraction_scale * organic / c.organic_max, 1.)
    if organic_fraction_squared:
        organic_fraction = organic_fraction**2
    mineral = 1. - organic_fraction
    sand_share = sand / (sand + clay)
    clay_share = 1. - sand_share
    solid_conductivity = mineral * (c.sand_conductivity * sand_share
        + c.clay_conductivity * clay_share) + c.organic_conductivity * organic_fraction
    mineral_porosity = .489 - .00126 * sand
    bulk_density = (1. - mineral_porosity) * c.particle_density
    dry_mineral = (.135 * bulk_density + 64.7) / (c.particle_density - .947 * bulk_density)
    dry = mineral * dry_mineral + organic_fraction * c.dry_organic_conductivity
    heat = 1.e6 * (mineral * (c.sand_heat_capacity_mj * sand_share
        + c.clay_heat_capacity_mj * clay_share) + organic_fraction * c.organic_heat_capacity_mj)
    return SoilThermalParameters(heat, solid_conductivity**(1. - porosity), dry)


def cheng_ground_optics(site, grid, land):
    """Snow-free replay ground optics from the accepted surface soil state."""
    from ..biogeophys.ground_albedo import ground_albedo, soil_albedo_from_state

    if site.soil_color is None or site.soil_color_classes is None:
        raise ValueError("Panama ground optics require archived soil color")
    soil = soil_albedo_from_state(land.land.soil, grid, site.soil_color,
        classes=site.soil_color_classes)
    history = jnp.full_like(soil.value, .6)
    ground = ground_albedo(soil.value, soil.value, history, history, 0.,
        resolved_snow=False)
    valid = soil.valid & jnp.all(land.land.snow.water == 0.) & (land.cover.albedo_fraction == 0.)
    return ground._replace(valid=ground.valid & valid)
