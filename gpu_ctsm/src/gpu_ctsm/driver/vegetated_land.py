"""Prepare current vegetation for a fractional/mosaic land energy root."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeophys.aerodynamics import AerodynamicParameters,CanopyTransfer,canopy_transfer,litter_resistance
from ..biogeophys.surface_layer import roughness_zeng_wang,surface_profiles
from ..biogeophys.canopy_energy import CanopyEnergyInputs
from ..biogeophys.fractional_exchange import CanopyMosaic
from ..biogeophys.ground_albedo import ground_shortwave
from .vegetation_canopy import LeafEnvironment,prepare_vegetation_radiation,vegetation_physiology,VegetationRadiation


class VegetationExchangeParameters(NamedTuple):
    leaf_width: jax.Array  # per distinct PFT, m
    roughness_ratio: jax.Array  # per PFT, source z0mr
    displacement_ratio: jax.Array  # per PFT, source displar
    ground_roughness: jax.Array
    aerodynamics: AerodynamicParameters
    litter_lai: jax.Array = .2
    litter_thickness: jax.Array = .05
    soil_evaporation_beta: jax.Array = .6
    soil_vapor_resistance: jax.Array = 100.
    ground_emissivity: jax.Array = .96
    zeta: jax.Array = 0.  # prescribed atmospheric stability for this advance


class VegetationBoundaryProperties(NamedTuple):
    exposed_lai: jax.Array  # per vegetated area
    exposed_sai: jax.Array
    canopy_emissivity: jax.Array  # source emv attenuation
    height: jax.Array
    bottom_height: jax.Array
    roughness: jax.Array
    displacement: jax.Array
    leaf_width: jax.Array
    valid: jax.Array


def vegetation_boundary_properties(prepared,p):
    """update_hlm_dynamics weighting and BiogeophysPreFluxCalcs emv.

    Exchange parameters are per PFT. Width is
    weighted by TOTAL LAI+SAI; roughness/displacement by top-crown footprint.
    """
    g=prepared.geometry;layers=prepared.layers
    npft=prepared.radiation_geometry.nrad.shape[-1]
    ids=jnp.clip(prepared.cohort_pft,0,npft-1)
    def mapped(value):return jnp.broadcast_to(value,(npft,))[ids]
    crown=prepared.crown_fraction
    weights=crown/jnp.where(prepared.vegetated_fraction>0.,prepared.vegetated_fraction,1.)
    lai=jnp.sum(jnp.sum(layers.exposed_lai,axis=-1)*weights)
    sai=jnp.sum(jnp.sum(layers.exposed_sai,axis=-1)*weights)
    height=jnp.max(jnp.where(crown>0.,g.height,0.))
    roughness_ratio=jnp.where(crown>0.,mapped(p.roughness_ratio),1.)
    displacement_ratio=jnp.where(crown>0.,mapped(p.displacement_ratio),0.)
    leaf_width=jnp.where(crown>0.,mapped(p.leaf_width),.04)
    top_weights=jnp.where(prepared.cohort_stratum==0,weights,0.)
    roughness=jnp.sum(roughness_ratio*g.height*top_weights)
    displacement=jnp.sum(displacement_ratio*g.height*top_weights)
    leaf_stem=(g.lai+g.sai)*crown
    width=jnp.sum(leaf_width*leaf_stem)/jnp.where(jnp.sum(leaf_stem)>0.,jnp.sum(leaf_stem),1.)
    emissivity=-jnp.expm1(-(lai+sai))
    valid=(prepared.valid&jnp.isfinite(height)&(height>0.)&jnp.isfinite(roughness)&(roughness>0.)
        &jnp.isfinite(displacement)&(displacement>=0.)&jnp.isfinite(width)&(width>0.)&(lai+sai>0.))
    return VegetationBoundaryProperties(lai,sai,emissivity,height,jnp.maximum(0.,jnp.minimum(.2,height-1.)),
        roughness,displacement,width,valid)


class VegetatedLandProblem(NamedTuple):
    energy_inputs: CanopyEnergyInputs  # per vegetated area, except stores/source per column (driver converts)
    transfer: CanopyTransfer
    mosaic: CanopyMosaic
    ground_shortwave: jax.Array  # trailing soil/snow/pond, W/m2 vegetated tile area
    radiation: VegetationRadiation
    environment: LeafEnvironment
    boundary: VegetationBoundaryProperties
    valid: jax.Array


def prepare_vegetated_land(plants,density,allometry,crown_parameters,leaf_area_parameters,
        spread,vai_widths,optics,traits,record,ground_temperature,ground_humidity,canopy_water,
        timestep,exchange_parameters,*,height_mode,leaf_mode,depth_mode=1,snow_depth=0.,
        active=True,height_reference='host_offset',cohort_pft=None,cohort_stratum=None,strata=1,
        canopy_snow=0.,radiation_clock=None,validity_policy='strict',ground=None,
        resolved_snow=None,subgrid_fluxes=None):
    """Source structural/attenuation boundary with prescribed stability profiles.

    Shortwave geometry is cached once; trial T/q/rb physiology is separate.
    The selected optics use one shared ground albedo for soil/snow/pond.
    zeta is prescribed; joint atmospheric stability remains an optional
    downstream solver. Stores are column amounts, never silently rescaled.
    """
    p=exchange_parameters
    if radiation_clock is not None and radiation_clock.ground is not None:ground=radiation_clock.ground
    if ground is not None:
        if resolved_snow is not None:ground=ground._replace(resolved_snow=jnp.asarray(resolved_snow,bool))
        if subgrid_fluxes is not None:ground=ground._replace(subgrid_fluxes=jnp.asarray(subgrid_fluxes,bool))
        optics=optics._replace(ground_albedo_direct=ground.direct,ground_albedo_diffuse=ground.diffuse)
    env=LeafEnvironment(record.temperature,record.specific_humidity,record.pressure,record.co2_partial_pressure,
        record.oxygen_partial_pressure,100.,.8,record.coszen,record.direct_shortwave,record.diffuse_shortwave)
    radiation=prepare_vegetation_radiation(plants,density,allometry,crown_parameters,leaf_area_parameters,
        spread,vai_widths,optics,traits,env,height_mode=height_mode,leaf_mode=leaf_mode,
        depth_mode=depth_mode,snow_depth=snow_depth,active=active,cohort_pft=cohort_pft,
        cohort_stratum=cohort_stratum,strata=strata,canopy_snow=canopy_snow,radiation_clock=radiation_clock,
        validity_policy=validity_policy)
    boundary=vegetation_boundary_properties(radiation,p)
    vegetated = radiation.vegetated_fraction > 0.
    surface=roughness_zeng_wang(boundary.exposed_lai,boundary.exposed_sai,boundary.displacement,
        jnp.where(vegetated, boundary.roughness, p.ground_roughness),
        p.ground_roughness,record.height,record.height,record.height,height_reference=height_reference)
    bare_surface=roughness_zeng_wang(0.,0.,0.,p.ground_roughness,p.ground_roughness,
        record.height,record.height,record.height,height_reference=height_reference)
    wind=jnp.maximum(record.wind,.1)
    profiles=surface_profiles(surface,wind,p.zeta)
    bare_profiles=surface_profiles(bare_surface,wind,p.zeta)
    air_t=record.temperature+.0098*surface.heat_height
    bare_t=record.temperature+.0098*bare_surface.heat_height
    transfer=canopy_transfer(wind,profiles.friction_velocity,profiles.heat_coefficient,profiles.vapor_coefficient,
        jnp.where(vegetated, boundary.leaf_width, .04),
        boundary.exposed_lai,boundary.exposed_sai,boundary.height,p.ground_roughness,
        air_t,ground_temperature,p.aerodynamics)
    bare=transfer._replace(heat_below=1./(bare_profiles.heat_coefficient*bare_profiles.friction_velocity),
        vapor_below=1./(bare_profiles.vapor_coefficient*bare_profiles.friction_velocity),valid=bare_profiles.valid)
    bare_sw=jnp.sum(record.direct_shortwave*(1.-radiation.radiation_geometry.ground_albedo_direct)+
        record.diffuse_shortwave*(1.-radiation.radiation_geometry.ground_albedo_diffuse))
    initial_defaults = False if radiation_clock is None else radiation_clock.initial_defaults
    dark = (radiation.radiation_geometry.coszen <= 0.) & ~jnp.asarray(initial_defaults)
    bare_sw = jnp.where(dark, 0., bare_sw)
    mosaic=CanopyMosaic(radiation.vegetated_fraction,bare,jnp.full(3,bare_sw),bare_t)
    x=CanopyEnergyInputs(air_t,record.specific_humidity,ground_temperature,ground_humidity,
        record.pressure,record.density,jnp.sum(radiation.vegetated_shortwave.canopy_absorbed),record.longwave,
        boundary.canopy_emissivity,p.ground_emissivity,boundary.exposed_lai,boundary.exposed_sai,0.,.8,
        canopy_water.liquid,canopy_water.snow,timestep,jnp.where(vegetated,
            litter_resistance(jnp.where(vegetated, transfer.leaf_air_speed, 1.),
                snow_depth,p.litter_lai,p.litter_thickness),0.),
        p.soil_evaporation_beta,p.soil_vapor_resistance)
    canopy_valid = boundary.valid & surface.valid & profiles.valid & transfer.valid
    valid=(jnp.where(vegetated, canopy_valid, radiation.valid)
        &bare_surface.valid&bare_profiles.valid&record.valid
        &jnp.isfinite(p.ground_emissivity)&(p.ground_emissivity>=0.)&(p.ground_emissivity<=1.))
    ground_sw=jnp.full(3,jnp.sum(radiation.vegetated_shortwave.ground_absorbed))
    if ground is not None:
        local=ground_shortwave(ground,record.direct_shortwave,record.diffuse_shortwave,radiation=radiation.radiation)
        bare_local=ground_shortwave(ground,record.direct_shortwave,record.diffuse_shortwave)
        ground_sw=local.absorbed
        mosaic=mosaic._replace(bare_absorbed_shortwave=jnp.where(dark, 0., bare_local.absorbed))
        valid &= local.valid&bare_local.valid
        valid &= (jnp.all(jnp.abs(ground.direct-radiation.radiation_geometry.ground_albedo_direct)<1e-12)
            &jnp.all(jnp.abs(ground.diffuse-radiation.radiation_geometry.ground_albedo_diffuse)<1e-12))
    return VegetatedLandProblem(x,transfer,mosaic,ground_sw,radiation,env,boundary,valid)


def vegetated_land_physiology(problem,traits,temperature,humidity,boundary_resistance,stress,
        maintenance_factor=1.,**leaf_options):
    env=problem.environment._replace(temperature=temperature,specific_humidity=humidity,
        boundary_resistance=boundary_resistance,soil_stress=stress)
    out=vegetation_physiology(problem.radiation,traits,env,maintenance_factor,**leaf_options)
    return out.canopy._replace(converged=out.valid&problem.valid)
