"""Atomic C/N reaction + organic-transport stage, before remaining host processes."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.organic_transport import prepare_organic_transport,organic_transport
from ..state.soil_biogeochemistry import SoilBiogeochemistryState
from ..state.soil_nitrogen import SoilNitrogenState
from .soil_reactions import soil_reaction_sources


class SoilReactionTransportStep(NamedTuple):
    state: SoilBiogeochemistryState
    reactions: object  # proposals; consume only on committed
    carbon_transport: object
    nitrogen_transport: object
    carbon_residual: jax.Array  # gC/m2, includes explicit operator exchange
    nitrogen_residual: jax.Array  # gN/m2
    committed: jax.Array  # THIS stage only, not full land/soil/gas record


def soil_reaction_transport_step(state,forcing,parameters,grid,mixing_parameters,active_layer,
        previous_active_layer,bedrock_index,timestep,*,supplemental_nitrogen,
        transport_spinup_multiplier=1.,use_methane=True,decomposition_anoxia=None,
        temperature_mode='q10',normalize_q10=True,no_frozen_nitrification=False,
        defer_mineral_precision=False):
    """Select reaction sources, solve C/N concurrently, fold bedrock and journal.

    Pointwise column transaction; vmap independent columns. Initial C/N,
    physical data and held boundaries remain explicit. Only flux_valid gates
    the concurrent solve: a negative untransported reaction candidate may be
    resolved by the source transport operator. Final C/N state and both mass
    journals commit together, or the initial state is restored.
    defer_mineral_precision is only for the enclosing leaching/precision
    transaction; it admits mineral candidates strictly greater than -1e-12
    without correcting them here. Default standalone calls remain nonnegative.

    Mineral leaching/precision control, methane/O2 evolution and outer accepted
    physical/clock commit still belong to the full host. This stage cannot
    certify a complete CNDriverNoLeaching or historical record by itself.
    """
    if jnp.ndim(state.carbon)!=2:raise ValueError('soil column transaction is pointwise; use vmap for columns')
    if jnp.shape(grid.thickness)!=(state.carbon.shape[-2],):raise ValueError('matching reaction/transport layers required')
    reactions=soil_reaction_sources(state,forcing,parameters,timestep,supplemental_nitrogen=supplemental_nitrogen,
        use_methane=use_methane,decomposition_anoxia=decomposition_anoxia,
        temperature_mode=temperature_mode,normalize_q10=normalize_q10,
        no_frozen_nitrification=no_frozen_nitrification)
    coefficients=prepare_organic_transport(grid,active_layer,previous_active_layer,bedrock_index,mixing_parameters)
    ct=organic_transport(state.carbon,reactions.carbon.source_increment,grid,coefficients,
        bedrock_index,timestep,spinup_multiplier=transport_spinup_multiplier)
    nt=organic_transport(state.nitrogen.organic,reactions.nitrogen.organic_source_increment,grid,coefficients,
        bedrock_index,timestep,spinup_multiplier=transport_spinup_multiplier)
    mineral=reactions.nitrogen.state_after_reactions
    candidate=SoilBiogeochemistryState(ct.concentration,SoilNitrogenState(nt.concentration,mineral.ammonium,mineral.nitrate))
    dz=jnp.asarray(grid.thickness);dt=jnp.asarray(timestep)
    carbon=(jnp.sum((candidate.carbon-state.carbon)*dz[:,None])
        +jnp.sum(reactions.carbon.respiration*dz[:,None])*dt
        -jnp.sum(forcing.carbon_litter*dz)*dt+jnp.sum(ct.advective_exchange+ct.diffusion_exchange))
    old_n=jnp.sum(state.nitrogen.organic,axis=-1)+state.nitrogen.ammonium+state.nitrogen.nitrate
    new_n=jnp.sum(candidate.nitrogen.organic,axis=-1)+candidate.nitrogen.ammonium+candidate.nitrogen.nitrate
    nimports=(jnp.sum(forcing.nitrogen_litter,axis=-2)+forcing.ammonium_import+forcing.nitrate_import
        +reactions.competition.supplement)
    nexports=reactions.competition.plant_uptake+reactions.nitrogen.gaseous_loss
    nitrogen=jnp.sum((new_n-old_n+(nexports-nimports)*dt)*dz)+jnp.sum(nt.advective_exchange+nt.diffusion_exchange)
    geometry_valid=(jnp.all(jnp.abs(jnp.asarray(forcing.soil.thickness)-dz)<1e-12)
        &jnp.all(jnp.abs(jnp.asarray(forcing.depth)-jnp.asarray(grid.nodes)[:-1])<1e-12))
    # Only a caller which runs the source precision stage may defer tiny
    # negative mineral candidates. Equality at the source threshold fails.
    floor=-1e-12 if defer_mineral_precision else 0.
    mineral_valid=(jnp.all((mineral.ammonium>floor)&(mineral.nitrate>floor)) if defer_mineral_precision
        else jnp.all((mineral.ammonium>=0.)&(mineral.nitrate>=0.)))
    valid=(mineral_valid&geometry_valid&reactions.flux_valid&ct.valid&nt.valid&jnp.isfinite(carbon)&(jnp.abs(carbon)<1e-8)
        &jnp.isfinite(nitrogen)&(jnp.abs(nitrogen)<1e-9))
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,state)
    return SoilReactionTransportStep(selected,reactions,ct,nt,carbon,nitrogen,valid)
