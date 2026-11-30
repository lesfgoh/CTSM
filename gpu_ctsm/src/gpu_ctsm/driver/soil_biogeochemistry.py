"""Atomic selected soil C12 stage: reactions/transport -> leaching -> precision."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.soil_biogeochemistry import SoilBiogeochemistryCheckpoint
from ..biogeochem.nitrogen_leaching import nitrate_leaching
from ..biogeochem.soil_precision import soil_precision_control
from .soil_transport import soil_reaction_transport_step


class SoilDrainageForcing(NamedTuple):
    liquid: jax.Array  # all physical soil layers, kg/m2
    interfaces: jax.Array  # physical soil edges, zero at top
    thickness: jax.Array
    drainage: jax.Array  # mm/s
    surface_runoff: jax.Array  # mm/s


class SoilBiogeochemistryStep(NamedTuple):
    checkpoint: SoilBiogeochemistryCheckpoint
    reaction_transport: object  # stage proposals; receipts apply only on final commit
    leaching: object
    precision: object
    carbon_residual: jax.Array
    nitrogen_residual: jax.Array
    committed: jax.Array  # selected soil stage, not outer physical/gas/clock record


def soil_biogeochemistry_step(checkpoint,forcing,parameters,grid,mixing_parameters,
        active_layer,previous_active_layer,bedrock_index,timestep,water,soluble_nitrate_fraction,
        *,supplemental_nitrogen,transport_spinup_multiplier=1.,use_methane=True,
        decomposition_anoxia=None,temperature_mode='q10',normalize_q10=True,no_frozen_nitrification=False):
    """Pointwise selected non-matrix/C12/non-FUN/split-N/default movement-off.

    Reaction inputs use pre-drainage physical fields; water carries explicit
    post-drainage fields, as the source splits ecosystem calls around physical
    drainage. Do not substitute the reaction-water snapshot for this boundary.
    Caller supplies actual accepted host ordering; no physical/gas/clock state
    advances here. The optional fast aqueous movement configuration is not
    implemented in this assembled stage.
    """
    reaction=soil_reaction_transport_step(checkpoint.pools,forcing,parameters,grid,mixing_parameters,active_layer,
        previous_active_layer,bedrock_index,timestep,supplemental_nitrogen=supplemental_nitrogen,
        transport_spinup_multiplier=transport_spinup_multiplier,use_methane=use_methane,
        decomposition_anoxia=decomposition_anoxia,temperature_mode=temperature_mode,
        normalize_q10=normalize_q10,no_frozen_nitrification=no_frozen_nitrification,defer_mineral_precision=True)
    return finish_soil_biogeochemistry(checkpoint, forcing, grid, timestep,
                                       water, soluble_nitrate_fraction, reaction)


def finish_soil_biogeochemistry(checkpoint, forcing, grid, timestep, water,
                               soluble_nitrate_fraction, reaction):
    """Apply post-drainage leaching and precision to the reaction receipt."""
    old=checkpoint.pools;n=old.carbon.shape[-2];dz=jnp.asarray(grid.thickness)
    if jnp.shape(checkpoint.carbon_truncation)!=(n,) or jnp.shape(checkpoint.nitrogen_truncation)!=(n,):
        raise ValueError('explicit cumulative truncation sinks must match decomposition layers')
    if jnp.size(water.thickness)<n:raise ValueError('physical soil must cover decomposition layers')
    leach=nitrate_leaching(reaction.state.nitrogen.nitrate,water.liquid,water.interfaces,
        water.thickness,water.drainage,water.surface_runoff,soluble_nitrate_fraction,timestep,allow_mineral_roundoff=True)
    drained=reaction.state._replace(nitrogen=reaction.state.nitrogen._replace(nitrate=leach.nitrate))
    precision=soil_precision_control(drained)
    candidate=SoilBiogeochemistryCheckpoint(precision.state,
        checkpoint.carbon_truncation+precision.carbon_truncation,
        checkpoint.nitrogen_truncation+precision.nitrogen_truncation)
    new=candidate.pools;r=reaction.reactions;dt=jnp.asarray(timestep)
    carbon=(jnp.sum((new.carbon-old.carbon)*dz[:,None])
        +jnp.sum((candidate.carbon_truncation-checkpoint.carbon_truncation)*dz)
        +jnp.sum(r.carbon.respiration*dz[:,None])*dt-jnp.sum(forcing.carbon_litter*dz)*dt
        +jnp.sum(reaction.carbon_transport.advective_exchange+reaction.carbon_transport.diffusion_exchange))
    def total_n(s):return jnp.sum(s.nitrogen.organic,axis=-1)+s.nitrogen.ammonium+s.nitrogen.nitrate
    inputs=(jnp.sum(forcing.nitrogen_litter,axis=-2)+forcing.ammonium_import+forcing.nitrate_import+r.competition.supplement)
    exports=r.competition.plant_uptake+r.nitrogen.gaseous_loss
    nitrogen=(jnp.sum((total_n(new)-total_n(old)+(exports-inputs)*dt
            +candidate.nitrogen_truncation-checkpoint.nitrogen_truncation-precision.mineral_import)*dz)
        +jnp.sum(reaction.nitrogen_transport.advective_exchange+reaction.nitrogen_transport.diffusion_exchange)
        +leach.drainage_export+leach.runoff_export-leach.numerical_import)
    geometry=jnp.all(jnp.abs(jnp.asarray(water.thickness)[:n]-dz)<1e-12)&jnp.all(
        jnp.abs(jnp.asarray(water.interfaces)[:n+1]-jnp.asarray(grid.interfaces)[:n+1])<1e-12)
    finite_sinks=jnp.all(jnp.isfinite(checkpoint.carbon_truncation))&jnp.all(jnp.isfinite(checkpoint.nitrogen_truncation))
    valid=(reaction.committed&leach.valid&precision.valid&geometry&finite_sinks
        &jnp.isfinite(carbon)&(jnp.abs(carbon)<1e-8)&jnp.isfinite(nitrogen)&(jnp.abs(nitrogen)<1e-9))
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,checkpoint)
    return SoilBiogeochemistryStep(selected,reaction,leach,precision,carbon,nitrogen,valid)
