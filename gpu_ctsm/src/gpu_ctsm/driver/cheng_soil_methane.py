"""Panama inputs for the accepted physical-to-soil/methane transaction."""
import jax
import jax.numpy as jnp

from ..biogeochem.methane_diffusion import GasSnow, GasSoil
from ..biogeochem.methane_production import MethaneProductionForcing
from ..biogeochem.organic_transport import OrganicTransportGrid
from ..biogeophys.soil_domain import hydrologic_grid
from ..biogeophys.soil_water import matric_suction
from .biogeochemical_record import SoilMethaneRecordInputs
from .methane_zone import MethanePatchBoundary, MethaneZoneForcing
from .soil_biogeochemistry import SoilDrainageForcing
from .water_storage_boundary import physical_water_storage


def cheng_soil_methane_inputs(cold_column, member, defaults, reactions, methane_site,
        record, *, ground_conductance, microtopography_sigma, surface_fraction,
        active_layer, previous_active_layer, bedrock_layer,
        patch_weight=None, patch_vegetated=None):
    """Bind patch areas for the selected non-hydraulic snow-free branch.

    The record adapter replaces the cold physical templates with actual
    pre/post-drainage states and accepted plant-water integrals. The daily
    transaction supplies held root, litter and NPP exports. The caller
    supplies the current ground conductance, pond fraction and active-layer
    diagnostics for this record.
    """
    h = member.hydraulics.porosity.size
    n = reactions.forcing.depth.size
    grid = cold_column.column.grid
    hydro = hydrologic_grid(grid, h)
    land = cold_column.land.land
    temperature, liquid, ice = (x[:h] for x in land.soil)
    porosity, _, suction, exponent = member.hydraulics
    dz = hydro.thickness
    zero = jnp.zeros((), dtype=temperature.dtype)
    zeros = jnp.zeros_like(temperature)
    if (patch_weight is None) != (patch_vegetated is None):
        raise ValueError("supply patch weights and vegetation flags together")
    weights = jnp.ones(1) if patch_weight is None else jnp.asarray(patch_weight)
    vegetation = jnp.ones(1, dtype=bool) if patch_vegetated is None else jnp.asarray(patch_vegetated, bool)
    if weights.ndim != 1 or not weights.size or weights.shape != vegetation.shape:
        raise ValueError("matching patch weights and vegetation flags required")
    patch_zero = jnp.zeros(weights.shape, dtype=temperature.dtype)
    layer_zero = jnp.zeros(weights.shape + temperature.shape, dtype=temperature.dtype)
    gas_soil = GasSoil(temperature, temperature[0], porosity, suction, exponent,
        (liquid / 1000. + ice / 917.) / dz, liquid, ice,
        cold_column.column.organic_density[:h], dz)
    gas_snow = GasSnow(*(jnp.zeros(1, dtype=temperature.dtype) for _ in range(4)),
        jnp.zeros(1, dtype=bool))
    gas_production = MethaneProductionForcing(temperature, dz, zeros, zero, zero,
        zeros, jnp.ones_like(reactions.forcing.depth), zeros, zero, zero, zeros)
    methane = defaults.methane
    patches = MethanePatchBoundary(layer_zero, layer_zero, patch_zero, patch_zero,
        jnp.broadcast_to(ground_conductance, weights.shape),
        jnp.broadcast_to(methane.nongrass_porosity_ratio, weights.shape), vegetation, weights)
    gas = MethaneZoneForcing(gas_soil, gas_snow, hydro.centers, hydro.interfaces,
        matric_suction(liquid, hydro, member.hydraulics), gas_production, patches,
        methane.atmosphere(record), ground_conductance, land.surface.water,
        surface_fraction, microtopography_sigma, record.pressure)
    storage = physical_water_storage(jax.tree.map(lambda x: jnp.asarray(x)[None, ...], land), plant_water=jnp.zeros(1),
        excess_ice=jnp.zeros_like(land.soil.ice[None, :]),
        aquifer_baseline=jnp.atleast_1d(land.aquifer.water),
        hydrologically_active=jnp.ones(1, dtype=bool), unresolved_snow=jnp.zeros(1, dtype=bool))
    organic = OrganicTransportGrid(grid.centers[:n+1], grid.interfaces[:n+2], grid.thickness[:n])
    drainage = SoilDrainageForcing(land.soil.liquid, grid.interfaces, grid.thickness, zero, zero)
    return SoilMethaneRecordInputs(reactions.forcing, reactions.parameters, organic,
        defaults.organic_mixing, active_layer, previous_active_layer, bedrock_layer,
        drainage, defaults.soluble_nitrate_fraction, gas, methane.zone, storage.stores,
        jnp.ones(1), zero, methane_site.grid_area_km2, 0, methane.saturation_threshold,
        methane_site.tws.slope, methane_site.tws.intercept, zero, zero, methane_site.latitude,
        methane.runoff_timescale, methane.high_latitude_factor, methane.surface_redox_timescale,
        nongrass_porosity_ratio=methane.nongrass_porosity_ratio)
