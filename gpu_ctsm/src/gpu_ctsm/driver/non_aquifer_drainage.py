"""Source non-aquifer diagnosis -> held boundary -> perched/lateral drainage."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeophys.groundwater import perched_water_table,theta_water_table
from ..biogeophys.perched_drainage import perched_drainage
from ..biogeophys.lateral_drainage import nonhillslope_lateral_drainage
from ..biogeophys.phase_change import enthalpy
from .water_cycle import total_water


class NonAquiferParameters(NamedTuple):
    bedrock_index: jax.Array
    slope_degrees: jax.Array
    baseflow_scalar: jax.Array
    baseflow_exponent: jax.Array
    minimum_specific_yield: jax.Array
    ice_exponent: jax.Array
    ponding_depth: jax.Array
    minimum_water: jax.Array


class NonAquiferPreDrainage(NamedTuple):
    perched: object
    table: object
    effective_porosity: jax.Array
    bedrock_index: jax.Array
    valid: jax.Array


class NonAquiferDrainageStep(NamedTuple):
    state: object  # proposed WaterCycleState; caller selects only when valid
    pre_drainage: object  # complete topology state with diagnosed table metadata
    perched: object
    lateral: object
    water_residual: jax.Array
    energy_residual: jax.Array  # J/m2, includes explicit source/precision terms
    energy_export: jax.Array  # J/m2, physical perched/lateral/ice exports
    source_energy_change: jax.Array  # J/m2, includes numerical import
    valid: jax.Array


class NonAquiferWaterOutput(NamedTuple):
    state: object  # unchanged aquifer stores, updated table metadata
    baseflow: jax.Array  # native signed lateral qflx_drain, NOT perched flow
    enthalpy_flux: jax.Array  # physical lateral + ice export, W/m2
    valid: jax.Array
    drainage: object


def prepare_non_aquifer_drainage(grid,soil,hydraulics,previous_table,bedrock_index,effective_porosity):
    """HydrologyNoDrainage: PerchedWaterTable uses OLD zwt, then ThetaBased.

    Diagnose before source snow topology. Hold these diagnostics and source
    effective porosity while the full pre-drainage physical state is completed.
    """
    perched=perched_water_table(grid,soil,hydraulics.porosity,previous_table)
    table=theta_water_table(grid,soil,hydraulics.porosity,bedrock_index)
    eff=jnp.asarray(effective_porosity)
    if eff.shape!=soil.liquid.shape:raise ValueError('held source effective porosity required')
    valid=perched.valid&table.valid&jnp.all(jnp.isfinite(eff)&(eff>=0.)&(eff<=hydraulics.porosity))
    return NonAquiferPreDrainage(perched,table,eff,jnp.asarray(bedrock_index),valid)


def non_aquifer_drainage_step(grid,state,hydraulics,prepared,parameters,perched_parameters,timestep):
    """Drain topology-complete state, keeping diagnosed tables held.

    No aquifer mass exchange, temperature re-solve or automatic pond overflow.
    Native SubsurfaceLateralFlow puts excess liquid into h2osfc and exports
    excess ice separately. Signed drainage includes its watmin credit.
    This stage is not yet a full water/thermal/clock record producer.
    """
    p=parameters
    pre=state._replace(aquifer=state.aquifer._replace(water_table_depth=prepared.table.depth))
    perched=perched_drainage(grid,pre.soil,hydraulics,prepared.perched.frost_depth,
        prepared.perched.perched_depth,*perched_parameters,timestep)
    lateral=nonhillslope_lateral_drainage(grid,perched.state,hydraulics,prepared.table.depth,
        p.bedrock_index,prepared.effective_porosity,p.slope_degrees,p.baseflow_scalar,p.baseflow_exponent,
        p.minimum_specific_yield,p.ice_exponent,p.ponding_depth,p.minimum_water,timestep)
    final=pre._replace(soil=lateral.soil,
        aquifer=pre.aquifer._replace(water_table_depth=lateral.water_table_depth),
        surface=pre.surface._replace(water=pre.surface.water+lateral.surface_water,
            enthalpy=pre.surface.enthalpy+lateral.surface_enthalpy))
    water=(total_water(final)-total_water(pre)+timestep*(perched.drainage+lateral.drainage+lateral.ice_runoff))
    export=timestep*(perched.enthalpy_flux+lateral.drainage_enthalpy_flux+lateral.ice_enthalpy_flux)
    source=lateral.source_energy_change+lateral.precision_enthalpy
    before=jnp.sum(enthalpy(*pre.soil))+pre.surface.enthalpy
    after=jnp.sum(enthalpy(*final.soil))+final.surface.enthalpy
    energy=after-before+export-source
    # The unused aquifer retains its stores exactly. Its depth
    # slot carries the source table metadata used by existing physical states.
    valid=(prepared.valid&perched.valid&lateral.valid&jnp.isfinite(water)&(jnp.abs(water)<1e-8)
        &(p.bedrock_index==prepared.bedrock_index)
        &(jnp.abs(p.slope_degrees-perched_parameters.slope_degrees)<1e-12)
        &(jnp.abs(p.minimum_specific_yield-perched_parameters.minimum_specific_yield)<1e-12)
        &jnp.isfinite(energy)&(jnp.abs(energy)<1e-6)
        &jnp.isfinite(pre.surface.water)&(pre.surface.water>=0.)&jnp.isfinite(pre.surface.enthalpy))
    return NonAquiferDrainageStep(final,pre,perched,lateral,water,energy,export,source,valid)
