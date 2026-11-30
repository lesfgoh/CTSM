"""Source-selected soil -> gas sequence with lagged oxygen feedback."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.nitrification import MethaneOxygen
from ..biogeochem.decomposition_scalars import decomposition_soil_potential
from ..biogeochem.methane_inundation import zone_inventory
from ..biogeochem.fates_npp_boundary import patch_npp_valid
from ..biogeochem.fates_patch_boundary import patch_roots_valid
from ..biogeochem.methane_exchange import fates_tiller_porosity
from .soil_biogeochemistry import finish_soil_biogeochemistry
from .soil_transport import soil_reaction_transport_step
from .methane_storage import methane_with_water_storage


class SoilMethaneCheckpoint(NamedTuple):
    soil: object  # SoilBiogeochemistryCheckpoint
    gas: object  # WaterCoupledMethaneCheckpoint


class SoilMethaneSoilReceipt(NamedTuple):
    forcing: object
    potential_valid: jax.Array
    soil: object


class SoilMethaneStep(NamedTuple):
    checkpoint: SoilMethaneCheckpoint
    soil: object
    gas: object
    carbon_residual: jax.Array  # diagnostic combined soil+CH4 carbon-fate receipt, gC/m2
    nitrogen_residual: jax.Array
    oxygen_residual: jax.Array
    committed: jax.Array


def soil_methane_step(checkpoint,reaction_forcing,soil_parameters,grid,mixing_parameters,
        active_layer,previous_active_layer,bedrock_index,timestep,drainage,soluble_nitrate_fraction,
        gas_forcing,gas_parameters,water_stores,column_weights,river_volume,grid_area_km2,gas_column,
        saturation_threshold,tws_slope,tws_intercept,snow_depth,runoff,latitude,runoff_timescale,
        high_latitude_factor,surface_redox_timescale,*,supplemental_nitrogen,transport_spinup_multiplier=1.,root_respiration_boundary=None,patch_npp_boundary=None,
        patch_root_boundary=None,nongrass_porosity_ratio=None,soil_receipt=None):
    """Selected vertical CENTURY/C12/non-FUN/methane-on/default movement-off.

    Pre-drainage physical reaction fields and post-drainage gas/leaching
    fields are distinct explicit inputs. This stage cannot recover the former
    from an endpoint packet. Incoming oxygen fields are replaced by the OLD
    accepted gas checkpoint. Actual HR and potential nitrification are derived
    from this soil proposal, not independent caller-supplied gas diagnostics.
    Outer physical/plant/clock and midnight transitions still need one commit.
    """
    old=checkpoint;nd=old.soil.pools.carbon.shape[-2];ng=gas_forcing.soil.temperature.size
    if nd>ng:raise ValueError('leading physical/decomposition gas mapping required')
    if soil_receipt is None:
        f, reaction, potential_valid = propose_soil_reaction(
            old, reaction_forcing, soil_parameters, grid, mixing_parameters,
            active_layer, previous_active_layer, bedrock_index, timestep,
            gas_forcing.soil.suction, supplemental_nitrogen=supplemental_nitrogen,
            transport_spinup_multiplier=transport_spinup_multiplier)
        soil = finish_soil_biogeochemistry(
            old.soil, f, grid, timestep, drainage, soluble_nitrate_fraction, reaction)
        soil_receipt = SoilMethaneSoilReceipt(f, potential_valid, soil)
    f, potential_valid, soil = soil_receipt
    r=soil.reaction_transport.reactions;dz=jnp.asarray(grid.thickness)
    respiration=jnp.zeros(ng).at[:nd].set(jnp.sum(r.carbon.respiration,axis=-1))
    litter=jnp.sum(r.carbon.respiration[:,:3]*dz[:,None]);som=jnp.sum(r.carbon.respiration[:,3:]*dz[:,None])
    nitrification=jnp.zeros(ng).at[:nd].set(r.gas.nitrification)
    mf=gas_forcing.production._replace(respiration=respiration,litter_respiration=litter,som_respiration=som,
        oxygen_scalar=r.scalars.oxygen,potential_nitrification=nitrification)
    root_valid=True
    if root_respiration_boundary is not None:
        if jnp.shape(root_respiration_boundary.value)!=(ng,):raise ValueError('FATES root export must match physical gas grid')
        mf=mf._replace(root_respiration=root_respiration_boundary.value)
        root_valid=root_respiration_boundary.valid
    gf=gas_forcing._replace(production=mf)
    npp_valid=True
    if patch_npp_boundary is not None:
        if patch_npp_boundary.aboveground.shape!=gf.patches.weight.shape:raise ValueError('source NPP must cover complete gas patch capacity')
        gf=gf._replace(patches=gf.patches._replace(annual_npp=patch_npp_boundary.annual_sum,
            aboveground_npp=patch_npp_boundary.aboveground,belowground_npp=patch_npp_boundary.belowground))
        npp_valid=patch_npp_valid(patch_npp_boundary)
    patch_valid=True
    if patch_root_boundary is not None:
        if nongrass_porosity_ratio is None:raise ValueError('explicit native nongrass porosity ratio required')
        if patch_root_boundary.root_fraction.shape!=gf.patches.root_fraction.shape:
            raise ValueError('source patch root export must match complete gas patch/layer capacity')
        gf=gf._replace(patches=gf.patches._replace(root_fraction=patch_root_boundary.root_fraction,
            tiller_porosity=fates_tiller_porosity(patch_root_boundary.woody_fraction,nongrass_porosity_ratio)))
        patch_valid=(patch_roots_valid(patch_root_boundary)&jnp.isfinite(nongrass_porosity_ratio)
            &(nongrass_porosity_ratio>=0.))
    gas=methane_with_water_storage(old.gas,gf,gas_parameters,water_stores,column_weights,river_volume,grid_area_km2,
        gas_column,saturation_threshold,tws_slope,tws_intercept,timestep,snow_depth,runoff,latitude,
        runoff_timescale,high_latitude_factor,surface_redox_timescale,days_per_year=soil_parameters.days_per_year)
    candidate=SoilMethaneCheckpoint(soil.checkpoint,gas.checkpoint)
    def methane_inventory(checkpoint):
        column=checkpoint.gas.column;fraction=column.inundation.fraction
        h=gf.soil.thickness
        return (1.-fraction)*zone_inventory(column.unsaturated,h)[0]+fraction*zone_inventory(column.saturated,h)[0]
    gas_column_result=gas.gas.gas.column
    # Soil HR has left organic C; NEM redirects its carbon fate between CO2
    # and methane. This journal is diagnostic even when ch4offline leaves
    # atmospheric CO2 exchange uncoupled; do not apply NEM twice in the host.
    carbon=(soil.carbon_residual+(methane_inventory(candidate.gas)-methane_inventory(old.gas))*12.011
        +(gas_column_result.net_carbon_adjustment+gas_column_result.methane_flux*12.011)*timestep
        -gas_column_result.mixing.methane_change*12.011)
    post=gf.soil
    geometry=(jnp.all(jnp.abs(drainage.liquid[:ng]-post.liquid)<1e-12)
        &jnp.all(jnp.abs(drainage.thickness[:ng]-post.thickness)<1e-12)
        &jnp.all(jnp.abs(jnp.asarray(grid.nodes)[:nd]-gf.nodes[:nd])<1e-12)
        &jnp.all(jnp.abs(f.soil.porosity-post.porosity[:nd])<1e-12)
        &jnp.all(jnp.abs(f.soil.exponent-post.exponent[:nd])<1e-12)
        &jnp.all(jnp.abs(f.soil.organic_matter-post.organic_matter[:nd])<1e-12)
        &(jnp.abs(soil_parameters.scalars.minimum_oxygen-gas_parameters.production.minimum_oxygen_scalar)<1e-12)
        &(jnp.abs(soil_parameters.anoxia.organic_max-gas_parameters.diffusion.organic_maximum)<1e-12))
    valid=(soil.committed&gas.committed&potential_valid&geometry&root_valid&npp_valid&patch_valid&jnp.isfinite(carbon)&(jnp.abs(carbon)<1e-8))
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,old)
    return SoilMethaneStep(selected,soil,gas,carbon,soil.nitrogen_residual,gas_column_result.oxygen_residual,valid)


def propose_soil_reaction(old, reaction_forcing, soil_parameters, grid,
        mixing_parameters, active_layer, previous_active_layer, bedrock_index,
        timestep, suction, *, supplemental_nitrogen, transport_spinup_multiplier=1.):
    """Use pre-drainage soil and the previous accepted methane oxygen."""
    nd = old.soil.pools.carbon.shape[-2]
    gas_old=old.gas.gas;diagnostic=gas_old.oxygen
    old_oxygen=MethaneOxygen(diagnostic.unsaturated_demand[:nd],gas_old.column.unsaturated.oxygen[:nd])
    potential=decomposition_soil_potential(reaction_forcing.soil.liquid,reaction_forcing.soil.thickness,
        reaction_forcing.soil.porosity,suction[:nd],reaction_forcing.soil.exponent)
    f=reaction_forcing._replace(oxygen=old_oxygen,decomposition_oxygen_stress=diagnostic.unsaturated_stress[:nd],
        soil=reaction_forcing.soil._replace(potential=potential.value))
    reaction = soil_reaction_transport_step(
        old.soil.pools, f, soil_parameters, grid, mixing_parameters,
        active_layer, previous_active_layer, bedrock_index, timestep,
        supplemental_nitrogen=supplemental_nitrogen,
        transport_spinup_multiplier=transport_spinup_multiplier,
        defer_mineral_precision=True)
    return f, reaction, potential.valid
