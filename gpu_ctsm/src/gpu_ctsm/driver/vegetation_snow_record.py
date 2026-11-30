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


class SurfaceShortwaveRecordRates(NamedTuple):
    """Broadband shortwave and canopy area indices at one physical substep."""
    incident: jax.Array  # W/m2 atmospheric direct+diffuse
    reflected: jax.Array  # W/m2 patch/column area
    absorbed: jax.Array  # W/m2 canopy+ground, patch/column area
    exposed_leaf_area_index: jax.Array = 0.
    exposed_stem_area_index: jax.Array = 0.


class SurfaceFluxRecordRates(NamedTuple):
    """Column/gridcell-mean history fluxes, positive to the atmosphere."""
    latent_heat: jax.Array  # W/m2; integrated record uses J/m2
    sensible_heat: jax.Array  # W/m2; integrated record uses J/m2
    runoff: jax.Array  # mm/s total runoff, solid ice excluded; integrate to mm
    shortwave: SurfaceShortwaveRecordRates | None = None
    canopy_sensible_heat: jax.Array = 0.
    ground_sensible_heat: jax.Array = 0.


def surface_shortwave_record_rates(direct_shortwave, diffuse_shortwave,
        patch_shortwave, *, geometry=None, weight=None):
    """Read actual patch shortwave components for monthly history rates.

    Reflected and absorbed energy come directly from the physical patch
    response. Reflected energy is never reconstructed as an incident-minus-
    absorbed budget residual. With ``weight`` (active patch area fraction),
    both patch terms are area weighted, while incident shortwave stays the
    atmospheric gridcell forcing from the record.
    """
    incident = jnp.sum(jnp.asarray(direct_shortwave) + jnp.asarray(diffuse_shortwave),
                       axis=-1)
    reflected = jnp.sum(patch_shortwave.reflected, axis=-1)
    absorbed = jnp.sum(patch_shortwave.canopy_absorbed + patch_shortwave.ground_absorbed,
                       axis=-1)
    leaf_area = stem_area = jnp.zeros_like(reflected)
    if geometry is not None:
        # FATES calc_areaindex, as exported to HLM's patch diagnostics.
        counted = jnp.arange(geometry.canopy_area.shape[-1]) < geometry.nrad[..., None]
        area = jnp.where(counted, geometry.canopy_area, 0.)
        leaf_area = jnp.maximum(.1, jnp.sum(
            area * jnp.where(counted, geometry.exposed_lai, 0.), axis=(-3, -2, -1)))
        stem_area = jnp.maximum(.1, jnp.sum(
            area * jnp.where(counted, geometry.exposed_sai, 0.), axis=(-3, -2, -1)))
    if weight is not None:
        weights = jnp.asarray(weight)
        # Patch axis is leading; keep any site/gridcell axes as trailing ones.
        weights = weights.reshape(weights.shape + (1,) * (reflected.ndim - weights.ndim))
        reflected = jnp.sum(weights * jnp.where(weights > 0., reflected, 0.))
        absorbed = jnp.sum(weights * jnp.where(weights > 0., absorbed, 0.))
        leaf_area = jnp.sum(weights * jnp.where(weights > 0., leaf_area, 0.))
        stem_area = jnp.sum(weights * jnp.where(weights > 0., stem_area, 0.))
    return SurfaceShortwaveRecordRates(incident, reflected, absorbed, leaf_area, stem_area)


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


def surface_flux_record_rates(output, shortwave_fluxes=None):
    """Read final column-mean history rates from an accepted physical output.

    Runoff comes from the completed water state, not from the earlier
    fractional-land diagnostic: source snow topology and non-deferred drainage
    export additional liquid after that stage. Shortwave fluxes are supplied
    explicitly by producers that carry a physical patch receipt; callers
    without one retain an explicit zero receipt with the same tree structure.
    """
    land = output.land if hasattr(output, "land") else output
    zero = jnp.zeros_like(land.surface_sensible_heat)
    if shortwave_fluxes is None:
        shortwave_fluxes = SurfaceShortwaveRecordRates(zero, zero, zero, zero, zero)
    return SurfaceFluxRecordRates(land.surface_latent_heat,
        land.surface_sensible_heat,
        liquid_runoff(land.water.runoff,land.water.aquifer.baseflow),
        shortwave_fluxes, getattr(land, "canopy_sensible_heat", zero),
        getattr(land, "ground_sensible_heat", zero))


def surface_flux_record_template(carbon_template):
    zero = jnp.asarray(0., dtype=jnp.result_type(carbon_template.gross))
    return SurfaceFluxRecordRates(zero, zero, zero,
        SurfaceShortwaveRecordRates(zero, zero, zero, zero, zero), zero, zero)


def vegetation_record_rates(output,carbon_rates,*,shortwave_fluxes=None):
    budget=output.shortwave_budget
    if budget is None:raise ValueError('vegetation record requires an actual shortwave budget')
    return VegetationRecordRates(carbon_rates,ShortwaveRecordRates(
        budget.optical_absorbed,budget.thermal_absorbed,budget.area_exchange),
        plant_water_record_rates(output),
        surface_flux_record_rates(output,shortwave_fluxes))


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


def vegetation_snow_rate_template(state,carbon_template,*,hydrologic_layers=None):
    snow=snow_record_rate_template(state)
    zero=jnp.zeros_like(snow.snowfall)
    return VegetationSnowRates(carbon_template,snow,ShortwaveRecordRates(zero,zero,zero),
        plant_water_record_template(state,hydrologic_layers=hydrologic_layers),
        surface_flux_record_template(carbon_template))


def vegetation_snow_rates(output,carbon_rates,*,shortwave_fluxes=None):
    """Pack rates for accepted-only interval integration, without committing.

    Rejected trials must pass through the ordinary interval controller. Both
    SW journals are retained: thermal input is not renamed atmospheric SW.
    The optional shortwave history receipt is likewise only integrated on
    accepted substeps.
    """
    if output.cached_forcing is None:raise ValueError('vegetation snow record requires cached radiation')
    budget=output.shortwave_budget
    return VegetationSnowRates(carbon_rates,snow_record_rates(output),
        ShortwaveRecordRates(budget.optical_absorbed,budget.thermal_absorbed,budget.area_exchange),
        plant_water_record_rates(output),
        surface_flux_record_rates(output,shortwave_fluxes))
