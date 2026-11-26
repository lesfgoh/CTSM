"""Source-ordered vertical CENTURY/FATES-C12 reactions before soil transport."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.soil_biogeochemistry import SoilBiogeochemistryState
from ..biogeochem.decomposition_scalars import vertical_decomposition_scalars
from ..biogeochem.decomposition import century_cascade,century_rate_constants,fates_litter_pool_flux,carbon_cascade_proposal
from ..biogeochem.decomposition_nitrogen import potential_nitrogen_demand,split_nitrogen_competition,nitrogen_reaction_proposal
from ..biogeochem.nitrification import nitrogen_gas_potentials


class SoilReactionForcing(NamedTuple):
    soil: object  # NitrogenGasSoil, physically mapped to decomposition layers
    oxygen: object  # MethaneOxygen or None for explicit methane-off branch
    depth: jax.Array  # actual source node depths, not inferred from thickness
    carbon_litter: jax.Array  # (..., three chemicals, layer), gC/m3/s, held FATES boundary
    nitrogen_litter: jax.Array  # gN/m3/s; do not invent N from C-only plant litter
    ammonium_import: jax.Array  # gN/m3/s, explicit deposition/fixation etc
    nitrate_import: jax.Array
    decomposition_oxygen_stress: object = None  # distinct methane output for optional anoxia scalar


class SoilReactionParameters(NamedTuple):
    scalars: object  # DecompositionScalarParameters
    lifetime_years: jax.Array
    respiration_fractions: jax.Array
    sand_percent: jax.Array
    gas: object  # NitrogenGasParameters
    anoxia: object  # AnaerobicParameters
    competition: object  # NitrogenCompetitionWeights
    som_cn_ratio: jax.Array
    days_per_year: jax.Array
    spinup_multiplier: object = 1.  # ordinary spinup_state=0; not forcing recycle count


class SoilReactionSources(NamedTuple):
    state_after_reactions: SoilBiogeochemistryState  # candidate only, not full soil state commit
    scalars: object
    cascade: object
    rates: object
    potential_nitrogen: object
    gas: object
    competition: object
    carbon: object  # carbon source increment feeds concurrent transport
    nitrogen: object  # organic-N increment feeds concurrent transport
    potential_respiration: jax.Array
    flux_valid: jax.Array
    reaction_valid: jax.Array


def soil_reaction_sources(state,forcing,parameters,timestep,*,supplemental_nitrogen,
        use_methane=True,decomposition_anoxia=None,temperature_mode='q10',normalize_q10=True,
        no_frozen_nitrification=False):
    """CNDriver selected order: rates -> potential -> gases -> competition -> actual.

    This assembler selects vertical CENTURY, FATES carbon-only plant PARTEH
    (plant N demand zero), non-FUN, split NH4/NO3. Supplemental N remains an
    explicit policy; pinned C12 defaults select it. External inputs enter
    source updates AFTER flux decisions: neither fresh litter nor newly
    imported mineral N is available to this step's potential/competition.

    Methane oxygen inputs are upstream model state; this does not replace the
    methane model. Unspecified decomposition_anoxia follows controlMod's
    anoxia=use_lch4 rule; an explicit override is a diagnostic configuration.
    No vertical transport, leaching, precision control or host
    commit occurs here. Use flux_valid/source increments for concurrent
    transport, then validate the transported checkpoint and whole-step journals.
    reaction_valid certifies only the zero-transport reaction candidate.
    """
    f=forcing;p=parameters
    if decomposition_anoxia is None:decomposition_anoxia=use_methane
    carbon=jnp.asarray(state.carbon)
    if carbon.shape!=state.nitrogen.organic.shape or carbon.ndim<2 or carbon.shape[-1]!=6:
        raise ValueError('matching C/N decomposition-layer and six-pool capacities required')
    n=carbon.shape[-2]
    if jnp.shape(f.soil.temperature)[-1:]!=(n,) or jnp.shape(f.depth)[-1:]!=(n,):
        raise ValueError('explicit physical/decomposition-layer mapping required')
    scalars=vertical_decomposition_scalars(f.soil.temperature,f.soil.potential,f.depth,p.scalars,
        temperature_mode=temperature_mode,normalize_q10=normalize_q10,use_methane=use_methane,
        anoxia=decomposition_anoxia,oxygen_stress=f.decomposition_oxygen_stress)
    cascade=century_cascade(p.sand_percent,p.respiration_fractions)
    rates=century_rate_constants(p.lifetime_years,scalars,days_per_year=p.days_per_year,
        spinup_multiplier=p.spinup_multiplier)
    potential=potential_nitrogen_demand(carbon,state.nitrogen.organic,rates,cascade,p.som_cn_ratio)
    # Source SoilBiogeochemPotential sums potential HR serially BEFORE N competition.
    def accumulate(i,total):return total+cascade.respiration[...,i]*potential.carbon_loss[...,i]
    respiration=jax.lax.fori_loop(0,8,accumulate,jnp.zeros_like(state.nitrogen.ammonium))
    gas=nitrogen_gas_potentials(state.nitrogen.ammonium,state.nitrogen.nitrate,respiration,
        scalars.temperature,scalars.moisture,f.soil,p.gas,p.anoxia,f.oxygen,
        use_methane=use_methane,no_frozen=no_frozen_nitrification)
    competition=split_nitrogen_competition(state.nitrogen.ammonium,state.nitrogen.nitrate,
        potential.immobilization,jnp.zeros_like(state.nitrogen.ammonium),gas.nitrification,
        gas.denitrification,gas.n2_n2o_ratio,p.competition,timestep,carbon_only=supplemental_nitrogen)
    input_c=fates_litter_pool_flux(f.carbon_litter);input_n=fates_litter_pool_flux(f.nitrogen_litter)
    cflux=carbon_cascade_proposal(carbon,input_c,rates,cascade,potential.mineral_demand,competition.fraction,timestep)
    nflux=nitrogen_reaction_proposal(state.nitrogen,input_n,f.ammonium_import,f.nitrate_import,
        potential,cflux,competition,timestep)
    flux_valid=scalars.valid&cascade.valid&rates.valid&potential.valid&gas.valid&competition.valid&cflux.flux_valid&nflux.flux_valid
    reaction_valid=flux_valid&cflux.valid&nflux.valid
    candidate=SoilBiogeochemistryState(cflux.carbon_after_reactions,nflux.state_after_reactions)
    return SoilReactionSources(candidate,scalars,cascade,rates,potential,gas,competition,cflux,nflux,
        respiration,flux_valid,reaction_valid)
