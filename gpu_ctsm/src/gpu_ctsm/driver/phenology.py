"""Daily site-memory/environment/cohort proposals with explicit PFT mapping."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.phenology_memory import update_phenology_memory
from ..biogeochem.site_phenology import transition_site_phenology
from ..biogeochem.cohort_phenology import SitePhenologyDrivers,CohortPhenologyParameters,cohort_phenology_step
from ..biogeophys.root_profiles import map_pft
from ..biogeochem.phenology_memory import cold_site_phenology
from ..biogeochem.running_summary import initialize_fixed_window
from ..state.vegetation import VegetationMemory
from ..state.environment import EnvironmentalSiteState
from ..biogeochem.litter import litter_valid
from ..biogeochem.fates_gas_boundary import respiration_hold_valid
from ..biogeochem.fates_npp_boundary import patch_npp_valid
from ..biogeochem.fates_patch_boundary import patch_roots_valid


class SitePhenologyDay(NamedTuple):
    memory: object
    transition: object
    habit: jax.Array  # (...,PFT), used to verify the cohort trait mapping
    valid: jax.Array

    @property
    def state(self):return self.transition.state


class EnvironmentalInitialization(NamedTuple):
    state: EnvironmentalSiteState
    valid: jax.Array


def initialize_environmental_site_memory(land,plants,clock,pfts,start_day_of_year,*,
        update_period=1800.,current_time_of_day=0.,litter=None,soil_litter_flux=None,respiration_hold=None,patch_npp=None,patch_roots=None):
    """Pinned site/patch memory defaults around explicitly supplied physical state.

    This does not reconstruct plant/soil pools or guess cohort leaf status.
    It is a cold initializer; restore the entire checkpoint instead on restart.
    """
    if not isinstance(land.auxiliary,VegetationMemory):raise ValueError('initialize VegetationMemory first')
    if plants.phenology is None:raise ValueError('initialize cohort phenology state')
    if land.auxiliary.temperature_summary is not None:raise ValueError('restore existing temperature summary instead of cold initialization')
    batch=land.land.soil.temperature.shape[:-1]
    temperature=jnp.full(batch,288.15)
    summary=initialize_fixed_window(temperature,update_period,offset=current_time_of_day)
    site=cold_site_phenology(pfts,jnp.broadcast_to(start_day_of_year,batch))
    land=land._replace(auxiliary=land.auxiliary._replace(temperature=temperature,temperature_summary=summary.state))
    if (litter is None)!=(soil_litter_flux is None):raise ValueError('initialize litter pools and held soil flux together')
    valid=summary.valid&site.valid
    if litter is not None:
        if jnp.shape(soil_litter_flux)[-2:-1]!=(3,):raise ValueError('soil litter flux requires chemical/decomp axes')
        valid=valid&litter_valid(litter)&jnp.all(jnp.isfinite(soil_litter_flux)&(soil_litter_flux>=0.),axis=(-2,-1))
    if respiration_hold is not None:
        if respiration_hold.gross.shape!=plants.diameter.shape:raise ValueError('explicit cohort hold initialization required')
        valid=valid&respiration_hold_valid(respiration_hold)
    if patch_npp is not None:valid=valid&patch_npp_valid(patch_npp)
    if patch_roots is not None:valid=valid&patch_roots_valid(patch_roots)
    return EnvironmentalInitialization(EnvironmentalSiteState(land,plants,clock,site.state,litter,soil_litter_flux,respiration_hold,patch_npp,patch_roots),valid)


def commit_environmental_site(initial,land,plants,clock,site_day,valid,*,litter=None,soil_litter_flux=None,respiration_hold=None,patch_npp=None,patch_roots=None):
    """Select the complete midnight-aligned daily checkpoint or restore all fields."""
    summary=land.auxiliary.temperature_summary
    old=initial.land.auxiliary.temperature_summary
    if summary is None or old is None:raise ValueError('initialize source temperature summaries')
    if any(jnp.ndim(x)!=0 for x in (valid,clock.step,site_day.valid,
            site_day.state.model_date,summary.index,old.index)):
        raise ValueError('environmental day commit is pointwise; use vmap for sites')
    valid=(jnp.asarray(valid,bool)&site_day.valid&(site_day.state.model_date==initial.phenology.model_date+1)
        &(old.index==0)&(summary.index==0)&(summary.definition.period==86400.)
        &(old.definition.period==86400.)
        &(summary.definition.update_period==old.definition.update_period)
        &(summary.definition.count==old.definition.count)
        &(summary.current_mean==0.)&jnp.isfinite(summary.mean)&(summary.mean>0.)
        &((clock.step-initial.clock.step)==old.definition.count))
    valid=valid&environmental_exports_valid(initial,litter,soil_litter_flux,respiration_hold,patch_npp,patch_roots)
    candidate=EnvironmentalSiteState(land,plants,clock,site_day.state,litter,soil_litter_flux,respiration_hold,patch_npp,patch_roots)
    state=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,initial)
    return EnvironmentalInitialization(state,valid)


def environmental_exports_valid(initial,litter,soil_litter_flux,respiration_hold,patch_npp,patch_roots=None):
    """Capacity/receipt checks shared by prototype-day and source-record commits."""
    valid=jnp.asarray(True)
    if (initial.litter is None)!=(litter is None) or (initial.soil_litter_flux is None)!=(soil_litter_flux is None):
        raise ValueError('preserve initialized litter and soil-boundary checkpoint fields')
    if litter is not None:
        if jnp.shape(soil_litter_flux)!=jnp.shape(initial.soil_litter_flux) or any(
                jnp.shape(a)!=jnp.shape(b) for a,b in zip(litter,initial.litter)):
            raise ValueError('preserve litter and decomposition-layer capacities')
        valid=valid&litter_valid(litter)&jnp.all(jnp.isfinite(soil_litter_flux)&(soil_litter_flux>=0.))
    if (initial.respiration_hold is None)!=(respiration_hold is None):
        raise ValueError('preserve initialized respiration hold checkpoint fields')
    if respiration_hold is not None:
        if any(jnp.shape(new)!=jnp.shape(old) for new,old in zip(respiration_hold,initial.respiration_hold)):
            raise ValueError('preserve cohort respiration hold capacities')
        valid=valid&respiration_hold_valid(respiration_hold)
    if (initial.patch_npp is None)!=(patch_npp is None):raise ValueError('preserve initialized patch NPP checkpoint fields')
    if patch_npp is not None:
        if any(jnp.shape(new)!=jnp.shape(old) for new,old in zip(patch_npp,initial.patch_npp)):
            raise ValueError('preserve patch NPP capacities')
        valid=valid&patch_npp_valid(patch_npp)
    if (initial.patch_roots is None)!=(patch_roots is None):raise ValueError('preserve initialized patch root checkpoint fields')
    if patch_roots is not None:
        if any(jnp.shape(new)!=jnp.shape(old) for new,old in zip(patch_roots,initial.patch_roots)):
            raise ValueError('preserve patch root capacities')
        valid=valid&patch_roots_valid(patch_roots)
    return valid


def prepare_site_phenology_day(state,latitude,day_of_year,parameters,patch_temperature24,patch_canopy_area,
        soil_liquid_volume,soil_temperature,soil_suction,root_fraction,max_rooting_index):
    """Date/memory then source environmental transitions, without committing.

    Patch temperatures are source 24-hour running means, not an instantaneous
    canopy temperature substituted for that input. The complete day host must
    commit this proposal with cohort metadata/plant pools after all checks.
    """
    memory=update_phenology_memory(state,patch_temperature24,patch_canopy_area,soil_liquid_volume,
        soil_temperature,soil_suction,root_fraction,max_rooting_index)
    transition=transition_site_phenology(memory.state,latitude,day_of_year,parameters)
    habit=jnp.broadcast_to(parameters.habit,transition.state.elongation.shape)
    return SitePhenologyDay(memory,transition,habit,memory.valid&transition.valid)


def cohort_phenology_from_site(plant,site_day,cohort_pft,pft_parameters,target_function,*,active=True):
    """Map site PFT drivers/traits to repeated cohort PFTs, then prepare pools.

    pft_parameters contains PFT values or shared scalars. Invalid active PFT
    IDs or inconsistent habits invalidate the proposal instead of silently
    adopting the clipped gather payload. The result can be used as the daily
    carbon stage's cohort_phenology callback. Site state still belongs to the
    outer daily transaction; this function alone never commits it.
    """
    if plant.phenology is None:raise ValueError('initialize cohort phenology state')
    site=site_day.state
    def mapped(value):
        return map_pft(jnp.broadcast_to(value,site.elongation.shape),cohort_pft,active=active)
    traits=[mapped(x) for x in pft_parameters]
    parameters=CohortPhenologyParameters(*(x.values for x in traits))
    status=mapped(site.drought_status);elongation=mapped(site.elongation);habit=mapped(site_day.habit)
    batch=status.values.shape[:-1]
    cold=jnp.broadcast_to(jnp.broadcast_to(site.cold_status,batch)[...,None],status.values.shape)
    drivers=SitePhenologyDrivers(cold,status.values,elongation.values)
    proposal=cohort_phenology_step(plant.phenology,plant.carbon,plant.diameter,parameters,
        drivers,target_function,active=active)
    valid=proposal.valid&status.valid&elongation.valid&habit.valid&\
        jnp.broadcast_to(site_day.valid,batch)[...,None]&jnp.where(active,parameters.habit==habit.values,True)
    for trait in traits:valid=valid&trait.valid
    return proposal._replace(valid=valid,fluxes=proposal.fluxes._replace(valid=valid))
