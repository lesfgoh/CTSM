"""Accepted carbon/snow rates and distinct optical/thermal record journals."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .snow_record import snow_record_rates,snow_record_rate_template
from .fractional_land import liquid_runoff


class ShortwaveRecordRates(NamedTuple):
    optical_absorbed: jax.Array  # W/m2; integrated records use J/m2
    thermal_absorbed: jax.Array
    area_exchange: jax.Array  # signed source thermal-minus-optical area term


class SurfaceFluxRecordRates(NamedTuple):
    """Column/gridcell-mean history fluxes, positive to the atmosphere."""
    latent_heat: jax.Array  # W/m2; integrated record uses J/m2
    sensible_heat: jax.Array  # W/m2; integrated record uses J/m2
    runoff: jax.Array  # mm/s total runoff, solid ice excluded; integrate to mm


class PlantWaterRecordRates(NamedTuple):
    transpiration: jax.Array  # mm/s column; integrated record uses mm
    root_extraction: jax.Array  # physical layer mm/s; integrated record uses mm
    patches: object = None  # optional per-patch transpiration and layer extraction


def plant_water_record_rates(output):
    physical=output.land
    roots=physical.water.soil.roots.sink
    transpiration = physical.column_transpiration
    if transpiration is None:
        transpiration = physical.canopy_fraction * physical.canopy.energy.exchange.transpiration
    return PlantWaterRecordRates(transpiration, roots, physical.patch_plant_water)


def plant_water_record_template(state, *, hydrologic_layers=None):
    roots=jnp.zeros_like(state.land.soil.liquid[..., :hydrologic_layers])
    patch_water = getattr(state.auxiliary, 'canopy_water', None)
    patches = None if patch_water is None else (
        jnp.zeros_like(patch_water.liquid),
        jnp.zeros(patch_water.liquid.shape + roots.shape, dtype=roots.dtype))
    return PlantWaterRecordRates(jnp.zeros_like(jnp.sum(roots,axis=-1)),roots,patches)


class VegetationSnowRates(NamedTuple):
    carbon: object  # same cohort carbon PyTree supplied by the vegetation host
    snow: object  # SnowRecordRates; source fixed-index refreezing
    shortwave: ShortwaveRecordRates
    plant_water: object = None  # accepted transpiration/extraction integrals
    surface_fluxes: object = None  # accepted latent/sensible heat and runoff rates


class VegetationRecordRates(NamedTuple):
    """Carbon and independent SW receipts without a snow-optics producer."""
    carbon: object
    shortwave: ShortwaveRecordRates
    plant_water: object = None
    surface_fluxes: object = None  # accepted latent/sensible heat and runoff rates


def surface_flux_record_rates(output):
    """Read final column-mean history rates from an accepted physical output.

    Runoff comes from the completed water state, not from the earlier
    fractional-land diagnostic: source snow topology and non-deferred drainage
    export additional liquid after that stage.
    """
    land = output.land if hasattr(output, "land") else output
    return SurfaceFluxRecordRates(land.surface_latent_heat,
        land.surface_sensible_heat,
        liquid_runoff(land.water.runoff,land.water.aquifer.baseflow))


def surface_flux_record_template(carbon_template):
    zero = jnp.asarray(0., dtype=jnp.result_type(carbon_template.gross))
    return SurfaceFluxRecordRates(zero, zero, zero)


def vegetation_record_rates(output,carbon_rates):
    budget=output.shortwave_budget
    if budget is None:raise ValueError('vegetation record requires an actual shortwave budget')
    return VegetationRecordRates(carbon_rates,ShortwaveRecordRates(
        budget.optical_absorbed,budget.thermal_absorbed,budget.area_exchange),
        plant_water_record_rates(output),surface_flux_record_rates(output))


def vegetation_record_rate_template(state,carbon_template,*,hydrologic_layers=None):
    zero=jnp.asarray(0.,dtype=jnp.result_type(carbon_template.gross))
    return VegetationRecordRates(carbon_template,ShortwaveRecordRates(zero,zero,zero),
        plant_water_record_template(state,hydrologic_layers=hydrologic_layers),
        surface_flux_record_template(carbon_template))


class SnowRecordParameters(NamedTuple):
    """Explicit site/model inputs; close over this configuration when JITing.

    Shape/internal-mixing choices are static Python configuration. No site
    defaults are inferred from the synthetic examples or unavailable restart.
    """
    topology: object
    soil_color: object
    grain_fits: object
    grain_parameters: object
    radiation_tables: object
    shape: str = 'sphere'
    bc_internal: bool = False
    dust_internal: bool = False


def vegetation_snow_rate_template(state,carbon_template):
    snow=snow_record_rate_template(state)
    zero=jnp.zeros_like(snow.snowfall)
    return VegetationSnowRates(carbon_template,snow,ShortwaveRecordRates(zero,zero,zero),
        plant_water_record_template(state),surface_flux_record_template(carbon_template))


def vegetation_snow_rates(output,carbon_rates):
    """Pack rates for accepted-only interval integration, without committing.

    Rejected trials must pass through the ordinary interval controller. Both
    SW journals are retained: thermal input is not renamed atmospheric SW.
    """
    if output.cached_forcing is None:raise ValueError('vegetation snow record requires cached radiation')
    budget=output.shortwave_budget
    return VegetationSnowRates(carbon_rates,snow_record_rates(output),
        ShortwaveRecordRates(budget.optical_absorbed,budget.thermal_absorbed,budget.area_exchange),
        plant_water_record_rates(output),surface_flux_record_rates(output))
