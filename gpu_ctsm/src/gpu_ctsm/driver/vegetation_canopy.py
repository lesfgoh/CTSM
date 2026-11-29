"""Evolving fixed-topology cohorts -> source geometry -> Norman/leaf fluxes.

Physical canopy strata, with explicit cohort-to-PFT radiative columns. Cohort IDs
remain fixed; this does not perform canopy competition, promotion or fusion.
Radiative fluxes are per vegetated area, carbon rates per individual. Actual
footprints and normalized radiative weights are both returned explicitly.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeophys.vegetation_geometry import cohort_geometry,vegetation_layers,CohortGeometry,VegetationLayers
from ..biogeophys.canopy_profiles import canopy_profiles
from ..biogeophys.canopy_aggregation import aggregate_canopy_layers,first_rate_owners,AggregatedCanopy
from ..biogeophys.leaf import saturation_specific_humidity,velocity_to_molar_conductance
from ..biogeophys.rates import canopy_gas_parameters,RateParameters
from ..biogeophys.photosynthesis import LeafInputs
from ..radiation import NormanInputs,NormanOutput,norman_radiation,apply_shortwave
from ..radiation.shortwave import ShortwaveFluxes,PatchShortwaveFluxes,mix_patch_shortwave
from .prescribed_canopy import solve_prescribed_canopy,PrescribedCanopyOutput


class CanopyOptics(NamedTuple):
    leaf_reflectance: jax.Array
    stem_reflectance: jax.Array
    leaf_transmittance: jax.Array
    stem_transmittance: jax.Array
    orientation: jax.Array
    clumping: jax.Array
    ground_albedo_direct: jax.Array
    ground_albedo_diffuse: jax.Array


class CanopyTraits(NamedTuple):
    vcmax25top: jax.Array
    jmax25top: jax.Array
    kp25top: jax.Array
    leaf_n_top: jax.Array
    nitrogen_decay_slope: jax.Array
    nitrogen_decay_intercept: jax.Array
    respiration_base: jax.Array
    rate_parameters: RateParameters


class LeafEnvironment(NamedTuple):
    temperature: jax.Array  # prescribed leaf K
    specific_humidity: jax.Array
    pressure: jax.Array
    co2_pressure: jax.Array
    oxygen_pressure: jax.Array
    boundary_resistance: jax.Array  # s/m
    soil_stress: jax.Array
    coszen: jax.Array
    direct_shortwave: jax.Array  # VIS,NIR, W/m2 vegetated area
    diffuse_shortwave: jax.Array


class VegetationCanopyOutput(NamedTuple):
    canopy: PrescribedCanopyOutput
    geometry: CohortGeometry
    layers: VegetationLayers
    crown_fraction: jax.Array  # actual cohort crown m2 / m2 patch ground
    vegetated_fraction: jax.Array  # sum of top-stratum footprints, <=1
    radiation_geometry: NormanInputs
    radiation: NormanOutput
    vegetated_shortwave: ShortwaveFluxes
    patch_shortwave: PatchShortwaveFluxes
    valid: jax.Array


class VegetationRadiation(NamedTuple):
    geometry: CohortGeometry
    layers: VegetationLayers
    crown_fraction: jax.Array
    vegetated_fraction: jax.Array
    radiation_geometry: NormanInputs
    radiation: NormanOutput
    vegetated_shortwave: ShortwaveFluxes
    patch_shortwave: PatchShortwaveFluxes
    plant_density: jax.Array
    active: jax.Array
    valid: jax.Array
    aggregation: AggregatedCanopy
    cohort_pft: jax.Array
    reuse_rates: bool
    cohort_stratum: jax.Array


class VegetationOpticalGeometry(NamedTuple):
    geometry: NormanInputs
    valid: jax.Array


def prepare_vegetation_radiation(state,plant_density,allometry,crown_parameters,leaf_area_parameters,
        spread,vai_widths,optics,traits,environment,*,height_mode,leaf_mode,depth_mode=1,snow_depth=0.,active=True,
        cohort_pft=None,cohort_stratum=None,strata=1,canopy_snow=0.,radiation_clock=None,validity_policy='strict',geometry_only=False):
    """Prepare geometry/radiation once outside trial canopy T/q energy roots."""
    if jnp.ndim(state.diameter)!=1:raise ValueError('vegetation_canopy expects one cohort axis; use vmap for patches')
    m=jnp.broadcast_to(jnp.asarray(active,bool),state.diameter.shape)
    ci=jnp.zeros(m.shape,jnp.int32) if cohort_stratum is None else jnp.broadcast_to(jnp.asarray(cohort_stratum),m.shape)
    if strata<1 or not jnp.issubdtype(ci.dtype,jnp.integer):
        raise ValueError('strata must be positive and cohort_stratum must contain integer indices')
    density=jnp.where(m,plant_density,0.)
    geo=cohort_geometry(state,allometry,crown_parameters,leaf_area_parameters,spread,traits.vcmax25top,
        jnp.sum(vai_widths),height_mode=height_mode,leaf_mode=leaf_mode,depth_mode=depth_mode,active=m&(ci==0))
    cover=jnp.sum(geo.crown_area*density)
    # UpdatePatchLAI visits complete strata from top to bottom. Lower crown
    # SLA/SAI use the total (not snow-exposed) LAI already accumulated above.
    above=jnp.sum(geo.lai*geo.crown_area*density)/jnp.where(cover>1e-30,cover,1.)
    for cl in range(1,strata):
        selected=m&(ci==cl)
        current=cohort_geometry(state,allometry,crown_parameters,leaf_area_parameters,spread,traits.vcmax25top,
            jnp.sum(vai_widths),height_mode=height_mode,leaf_mode=leaf_mode,depth_mode=depth_mode,
            lai_above=above,active=selected)
        geo=jax.tree.map(lambda old,new:jnp.where(selected,new,old),geo,current)
        above=above+jnp.sum(current.lai*current.crown_area*density)/jnp.where(cover>1e-30,cover,1.)
    layers=vegetation_layers(geo,vai_widths,snow_depth,active=m)
    crown=geo.crown_area*density
    ids=jnp.arange(m.size) if cohort_pft is None else jnp.asarray(cohort_pft)
    aggregation=aggregate_canopy_layers(layers,crown,ci,ids,cover,
        strata=strata,pfts=jnp.shape(optics.orientation)[-1],active=m)
    counted=jnp.arange(layers.total_lai.shape[-1])<layers.count[...,None]
    geometry=NormanInputs(aggregation.exposed_lai,aggregation.exposed_sai,aggregation.canopy_area,
        aggregation.count,*optics[:6],optics.ground_albedo_direct,optics.ground_albedo_diffuse,canopy_snow,environment.coszen)
    geometry_valid = (aggregation.valid & jnp.all(geo.valid & layers.valid)
        & jnp.all(~m | (jnp.isfinite(density) & (density > 0.)))
        & jnp.isfinite(cover) & (cover >= 0.) & (cover <= 1.))
    if geometry_only:
        return VegetationOpticalGeometry(geometry, geometry_valid)
    if radiation_clock is None:
        radiation=norman_radiation(geometry,validity_policy=validity_policy)
        initial_defaults=False
    else:
        if validity_policy not in ('strict','source'):raise ValueError('validity_policy must be strict or source')
        cached=radiation_clock.geometry
        if geometry.exposed_lai.shape!=cached.exposed_lai.shape or geometry.nrad.shape!=cached.nrad.shape:
            raise ValueError('cached radiation and current canopy capacities must match')
        # FatesSunShadeFracs uses current exposed LAI with the cached sun
        # fraction and cached absorbed-light coefficients from SurfaceAlbedo.
        geometry=geometry._replace(coszen=cached.coszen,canopy_snow=cached.canopy_snow,
            ground_albedo_direct=cached.ground_albedo_direct,ground_albedo_diffuse=cached.ground_albedo_diffuse)
        radiation=radiation_clock.response
        if validity_policy=='strict':
            radiation=radiation._replace(valid=radiation.valid&radiation.physical_valid)
        initial_defaults=radiation_clock.initial_defaults
    sw=apply_shortwave(geometry,radiation,environment.direct_shortwave,environment.diffuse_shortwave)
    env=environment
    dark = (geometry.coszen <= 0.) & ~jnp.asarray(initial_defaults)
    patch_sw=mix_patch_shortwave(sw,cover,env.direct_shortwave,env.diffuse_shortwave,
        jnp.where(dark, 1., geometry.ground_albedo_direct),
        jnp.where(dark, 1., geometry.ground_albedo_diffuse))
    valid=geometry_valid & patch_sw.valid & sw.valid
    return VegetationRadiation(geo,layers,crown,cover,geometry,radiation,sw,patch_sw,density,counted&m[...,None],valid,
        aggregation,ids,state.carbon.leaf.shape[-1]==1,ci)


def vegetation_physiology(prepared,traits,environment,maintenance_factor=1.,**leaf_options):
    """Recompute capacities/gas/respiration and leaf fluxes at trial T/q/rb."""
    geo=prepared.geometry;layers=prepared.layers
    crown=prepared.crown_fraction;cover=prepared.vegetated_fraction
    geometry=prepared.radiation_geometry;radiation=prepared.radiation
    sw=prepared.vegetated_shortwave;density=prepared.plant_density
    env=environment
    ids=jnp.clip(prepared.cohort_pft,0,geometry.nrad.shape[-1]-1)
    ci=jnp.clip(prepared.cohort_stratum,0,geometry.nrad.shape[-2]-1)
    total_lai=prepared.aggregation.total_lai[ci,ids]
    exposed_lai=prepared.aggregation.exposed_lai[ci,ids]
    above=jnp.cumsum(prepared.aggregation.stratum_lai)-prepared.aggregation.stratum_lai
    profiles=canopy_profiles(total_lai,above[ci],traits.vcmax25top,traits.jmax25top,traits.kp25top,
        traits.leaf_n_top,traits.nitrogen_decay_slope,traits.nitrogen_decay_intercept,env.temperature,
        1.,env.soil_stress,traits.rate_parameters,traits.respiration_base,active=prepared.active)
    # Reproduce source rate_mask_z ownership in the single-leaf-age branch.
    # Array order is the source tallest->shorter physiology traversal order.
    owners=first_rate_owners(ci*geometry.nrad.shape[-1]+ids,prepared.active)
    profiles=jax.tree.map(lambda x:jnp.where(prepared.reuse_rates,
        jnp.take_along_axis(x,owners,axis=0),x),profiles)
    vc,jm,kp,g0,g1,g2=[x[...,None] for x in profiles.rates]
    gas=canopy_gas_parameters(env.pressure,env.oxygen_pressure,env.temperature)
    _,es=saturation_specific_humidity(env.temperature,env.pressure)
    inputs=LeafInputs(sw.leaf_par[ci,ids],vc,jm,profiles.respiration[...,None],.1,g0,g1,
        velocity_to_molar_conductance(env.pressure,env.temperature)/env.boundary_resistance,
        env.pressure,env.co2_pressure,env.oxygen_pressure,env.pressure*env.specific_humidity/.622,
        env.temperature,gas.co2_compensation,gas.kc,gas.ko,kp,g2,es)
    canopy=solve_prescribed_canopy(inputs,radiation.sunlit_fraction[ci,ids],sw.leaf_area[ci,ids],
        exposed_lai,profiles.respiration,crown,density,env.boundary_resistance,env.pressure,
        env.temperature,maintenance_factor,active=prepared.active,**leaf_options)
    patch_sw=prepared.patch_shortwave
    valid=prepared.valid&canopy.converged
    return VegetationCanopyOutput(canopy,geo,layers,crown,cover,geometry,radiation,sw,patch_sw,valid)


def vegetation_canopy(state,plant_density,allometry,crown_parameters,leaf_area_parameters,
        spread,vai_widths,optics,traits,environment,maintenance_factor=1.,*,height_mode,
        leaf_mode,depth_mode=1,snow_depth=0.,active=True,cohort_pft=None,cohort_stratum=None,strata=1,
        canopy_snow=0.,radiation_clock=None,validity_policy='strict',**leaf_options):
    """Source geometry and nonhydraulic Ryan/C3 physiology at prescribed T/q.

    State/density end in cohort (plus leaf-age on carbon.leaf); optical
    parameters end in PFT,band; cohort_pft maps cohorts to those columns
    (default: one distinct PFT per cohort). Traits are per cohort. Use vmap
    for independent patches. cohort_stratum maps cohorts to zero-based physical
    strata; strata is their static count. Geometry updates from top to bottom.
    Cohorts must be ordered tallest to shortest for source rate-mask reuse.
    Growing geometry is recomputed on every call; no example constants are
    captured. canopy_snow supplies intercepted-snow optical cover when no
    clock is provided; a clock uses the previously committed optical snapshot.
    snow_depth controls ground-snow burial without removing total LAI/N attenuation.
    Bare/vegetated shortwave is mixed explicitly. Longwave, turbulent heat
    and water mixing remain a separate land boundary.
    """
    prepared=prepare_vegetation_radiation(state,plant_density,allometry,crown_parameters,
        leaf_area_parameters,spread,vai_widths,optics,traits,environment,height_mode=height_mode,
        leaf_mode=leaf_mode,depth_mode=depth_mode,snow_depth=snow_depth,active=active,cohort_pft=cohort_pft,
        cohort_stratum=cohort_stratum,strata=strata,canopy_snow=canopy_snow,radiation_clock=radiation_clock,
        validity_policy=validity_policy)
    return vegetation_physiology(prepared,traits,environment,maintenance_factor,**leaf_options)


def prepare_patch_vegetation_radiation(patch, allometry, crown_parameters,
        leaf_area_parameters, spread, vai_widths, optics, traits, environment,
        *, strata, height_mode, leaf_mode, **options):
    """Prepare one patch using its accepted demographic canopy and PFT slots.

    The caller maps PFT allometric traits and the current
    damage class onto cohort slots before calling. Patch-area normalization
    and conversion of native one-based canopy layers are owned here.
    """
    cohorts = patch.cohorts
    active = patch.active & cohorts.active
    area_valid = jnp.isfinite(patch.area) & (patch.area > 0.)
    density = jnp.where(active, cohorts.number, 0.) / jnp.where(area_valid, patch.area, 1.)
    phenology = cohorts.plants.phenology
    allometry = allometry._replace(
        canopy_trim=cohorts.canopy_trim,
        leaf_elongation=phenology.leaf_elongation,
        root_elongation=phenology.root_elongation,
        stem_elongation=phenology.stem_elongation)
    result = prepare_vegetation_radiation(
        cohorts.plants, density, allometry, crown_parameters, leaf_area_parameters,
        spread, vai_widths, optics, traits, environment,
        height_mode=height_mode, leaf_mode=leaf_mode, active=active,
        cohort_pft=cohorts.pft, cohort_stratum=cohorts.canopy_layer - 1,
        strata=strata, **options)
    layers_valid = (patch.layers >= 1) & (patch.layers <= strata)
    layers_valid &= jnp.all(jnp.where(active,
        (cohorts.canopy_layer >= 1) & (cohorts.canopy_layer <= patch.layers), True))
    return result._replace(valid=result.valid & (~patch.active | (area_valid & layers_valid)))
