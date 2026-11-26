"""Source-ordered fixed-topology daily turnover and staged allocation."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.carbon import CohortPlantState
from ..biogeochem.diameter import DiameterCorrection
from ..biogeochem.growth import PhaseThreeAllocation
from ..biogeochem.carbon_balance import daily_carbon_budget,DailyCarbonBudget
from ..biogeochem.turnover import maintenance_turnover,age_leaves,carbon_total,active_pools,MaintenanceTurnover,LeafAging
from ..biogeochem.allocation import allocate_phase_one,allocate_phase_two,PhaseOneAllocation,PhaseTwoAllocation
from ..biogeochem.herbivory import graze,Herbivory
from ..biogeochem.phenology_fluxes import apply_phenology,PhenologyUpdate


class CarbonDayStage(NamedTuple):
    state: CohortPlantState
    budget: DailyCarbonBudget
    turnover: MaintenanceTurnover
    aging: LeafAging
    allocation: PhaseOneAllocation
    pending_carbon: jax.Array  # kgC/individual, must feed remaining allocation phases
    carbon_residual: jax.Array  # pools + turnover/herbivory + pending + respiration - gross
    needs_further_allocation: jax.Array
    valid: jax.Array  # certifies this stage, not complete FATES dynamics
    target_allocation: PhaseTwoAllocation | None = None
    diameter_correction: DiameterCorrection | None = None
    growth_allocation: PhaseThreeAllocation | None = None
    herbivory: Herbivory | None = None
    phenology: PhenologyUpdate | None = None
    total_litter: object = None  # phenological + maintenance, excludes grazed return
    cohort_phenology: object = None  # optional status/elongation/target/flux proposal


def carbon_day_stage(state,buffer,targets,turnover_parameters,growth_fraction,priority,
        canopy_layer,is_drought,*,deciduous=False,hydraulic_dormant=False,active=True,phase_two=False,prepare_allocation=None,growth_allocation=None,grazing=None,phenology=None,cohort_phenology=None,carbon_window_seconds=86400.):
    """EDMain order: phenology, budget, grazing, turnover, aging, allocation.

    Optional GrazingInputs follows the source budget -> grazing -> turnover
    order. Herbivory has separate litter/atmosphere receipts and must not be
    added to maintenance turnover's replacement-allocation flux. Earlier
    same-day phenological operations can be supplied as PhenologyInputs;
    their litter joins turnover for replacement allocation. Environmental
    decisions are not inferred here. targets comes
    from the allometry kernels at the current diameter. Later allocation,
    mortality and soil/litter routing remain mandatory downstream work.
    phase_two and both callbacks are static choices. growth_allocation(state,
    balance) optionally applies source phase three and requires phase_two=True.
    Bind prepare_allometric_allocation in a closure to correct diameter after
    aging and recompute targets before allocation. Otherwise targets and
    diameter consistency are the caller's responsibility. Do not reset buffers or discard pending_carbon here.
    carbon_window_seconds validates accumulator coverage only; it does not
    rescale flux totals or daily turnover. The source-phase cold first call
    can supply its actual partial window; ordinary days retain 86400 seconds.
    """
    if growth_allocation is not None and not phase_two:
        raise ValueError('phase-three callback requires phase_two=True')
    if phenology is not None and cohort_phenology is not None:
        raise ValueError('supply prescribed phenology or a cohort phenology callback')
    working=state;cohort_result=None
    phenology_result=None;pre_budget=state.carbon;phenology_valid=True
    if cohort_phenology is not None:
        if state.phenology is None:raise ValueError('initialize cohort phenology state')
        cohort_result=cohort_phenology(state)
        phenology_result=cohort_result.fluxes
        pre_budget=phenology_result.pools
        phenology_valid=cohort_result.valid&phenology_result.valid
        working=state._replace(phenology=cohort_result.plan.state)
    elif phenology is not None:
        phenology_result=apply_phenology(state.carbon,phenology,active=active)
        pre_budget=phenology_result.pools;phenology_valid=phenology_result.valid
    budget=daily_carbon_budget(buffer,growth_fraction,pre_budget.storage,active=active,day_seconds=carbon_window_seconds)
    herbivory=None;pre_turnover=pre_budget;herbivory_valid=True;consumed=0.
    if grazing is not None:
        herbivory=graze(pre_budget,grazing,budget.net,active=active)
        pre_turnover=herbivory.pools;herbivory_valid=herbivory.valid;consumed=herbivory.consumed
    turnover=maintenance_turnover(pre_turnover,turnover_parameters,canopy_layer,
        ~jnp.asarray(deciduous,bool),is_drought,active=active)
    total_litter=turnover.litter if phenology_result is None else jax.tree.map(
        jnp.add,turnover.litter,phenology_result.litter)
    aging=age_leaves(turnover.pools,turnover_parameters,canopy_layer,active=active)
    corrected_state=working
    correction=None
    preparation_valid=True
    if prepare_allocation is not None:
        prepared=prepare_allocation(working._replace(carbon=aging.pools))
        corrected_state=prepared.state
        targets=prepared.targets
        correction=prepared.correction
        preparation_valid=prepared.valid
    allocation=allocate_phase_one(aging.pools,jnp.sum(total_litter.leaf,axis=-1),
        total_litter.fine_root,priority,targets.storage,budget.net,
        deciduous=deciduous,hydraulic_dormant=hydraulic_dormant,active=active)
    target_allocation=None
    final=allocation.pools;pending=allocation.remaining
    allocation_valid=allocation.valid
    if phase_two:
        target_allocation=allocate_phase_two(final,targets,pending,
            hydraulic_dormant=hydraulic_dormant,active=active)
        final=target_allocation.pools;pending=target_allocation.remaining
        allocation_valid &= target_allocation.valid
    final_state=corrected_state._replace(carbon=final)
    growth_result=None
    if growth_allocation is not None:
        growth_result=growth_allocation(final_state,pending)
        final_state=growth_result.state
        final=final_state.carbon;pending=growth_result.remaining
        allocation_valid &= growth_result.valid
    old=active_pools(state.carbon,active)
    residual=(carbon_total(final)-carbon_total(old)+carbon_total(total_litter)
        +consumed+pending+budget.maintenance+budget.growth-budget.gross)
    valid=(budget.valid&phenology_valid&herbivory_valid&turnover.valid&aging.valid&preparation_valid&allocation_valid
        &jnp.where(active,targets.valid&jnp.isfinite(state.diameter)&(state.diameter>0.),True)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return CarbonDayStage(final_state,budget,turnover,aging,allocation,
        pending,residual,pending>1e-30,valid,target_allocation,correction,growth_result,herbivory,phenology_result,total_litter,cohort_result)
