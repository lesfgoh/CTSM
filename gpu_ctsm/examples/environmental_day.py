"""Single-patch environmental phenology with a prototype daily host schedule.

Synthetic parameterization, explicit external calendar/albedo schedule. This
extends the vegetated_land experiment; it is not a historical spin-up runner.
The pinned CTSM first-step dynamics gate and its shifted accumulation window
still need a separate source-phase host integration.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import vegetated_land as host
from gpu_ctsm.biogeophys.soil_water import matric_suction
from gpu_ctsm.biogeochem.growth import growth_targets
from gpu_ctsm.driver.phenology import (
    prepare_site_phenology_day,cohort_phenology_from_site,commit_environmental_site)
from gpu_ctsm.biogeochem.litter import tissue_litter_input,fragment_litter,litter_total
from gpu_ctsm.driver.soil_bgc_flux import soil_litter_boundary
from gpu_ctsm.biogeochem.fates_gas_boundary import prepare_respiration_hold
from gpu_ctsm.biogeochem.fates_npp_boundary import net_allocation_from_carbon_stage,fates_patch_npp


class EnvironmentalParameters(NamedTuple):
    latitude: object
    site: object
    cohort: object
    max_rooting_index: object


class EnvironmentalDayOutput(NamedTuple):
    state: object
    audit: object
    phenology: object  # proposal; consume only on committed
    committed: object
    litter: object = None  # uncommitted proposal unless committed
    soil_boundary: object = None
    plant_litter_residual: object = None  # kgC/patch m2, soil export remains explicit


class EnvironmentalLitterParameters(NamedTuple):
    tissue: object  # TissueLitterParameters, already mapped to cohorts
    fragmentation: object
    temperature_scalar: object  # explicit HLM decomposition scalar, per soil layer
    moisture_scalar: object
    decomp_thickness: object
    decomp_id: object  # zero-based soil -> decomposition map
    wood_cellulose: object
    wood_lignin: object


def advance_environmental_day(initial,forcing,next_forcing,doalb,day_of_year,parameters,*,
        source_snow,record_seconds=1800.,vcmax=50.,pft_profiles=host.PFT_ROOTS,
        cohort_pft=host.PFT_IDS,cohort_stratum=None,strata=1,max_attempts=128,
        validity_policy='strict',grazing=None,litter_parameters=None):
    """Physics -> running summary -> daily dynamics -> next optics, atomically.

    day_of_year is the calendar date at the midnight dynamics call, not the
    date of the preceding forcing window. Site model_date never resets when
    forcing is recycled. Summary/physical/site/cohort/clock state all roll back
    together. The single-patch area ratio uses the upper-stratum footprint.
    Optional litter pools and held soil-boundary flux share the checkpoint;
    this exports carbon to the soil boundary, without advancing decomposition.
    Pending allocation remains an explicit receipt awaiting seed routing.
    """
    land,plants,clock,site=initial.land,initial.plants,initial.clock,initial.phenology
    if (initial.litter is None)!=(litter_parameters is None):
        raise ValueError('initialize persistent litter state and provide its parameters together')
    if land.auxiliary.temperature_summary is None:
        raise ValueError('initialize environmental site memory')
    n=forcing.temperature.shape[0]
    if n<1 or abs(n*record_seconds-86400.)>1e-8:
        raise ValueError('supply one complete midnight-aligned day')
    prefix=host.initialize_clocked_carbon_day(land,clock,host.TEMPLATE)
    def step(day,inputs):
        record,next_record,due=inputs
        def advance(day):
            packet=host.integrate_with_clock(day.land,plants,record,next_record,day.clock,due,vcmax,
                pft_profiles=pft_profiles,cohort_pft=cohort_pft,cohort_stratum=cohort_stratum,strata=strata,
                max_attempts=max_attempts,validity_policy=validity_policy,
                phase_change_model='clapp_hornberger',source_snow=source_snow,record_seconds=record_seconds)
            accepted=host.accumulate_clocked_record(day,packet)
            return accepted.state,accepted.committed
        return jax.lax.cond(day.failed,lambda d:(d,jnp.asarray(False)),advance,day)
    take_prefix=lambda tree:jax.tree.map(lambda x:x[:-1],tree)
    prefix,commits=jax.lax.scan(jax.checkpoint(step),prefix,
        (take_prefix(forcing),take_prefix(next_forcing),doalb[:-1]))
    record=jax.tree.map(lambda x:x[-1],forcing)
    next_record=jax.tree.map(lambda x:x[-1],next_forcing)
    # Do not commit midnight optics yet: daily dynamics must precede them.
    interval=host.integrate(prefix.land,plants,record,vcmax,pft_profiles,cohort_pft,
        cohort_stratum,strata,prefix.clock,max_attempts=max_attempts,validity_policy=validity_policy,
        phase_change_model='clapp_hornberger',source_snow=source_snow,record_seconds=record_seconds)
    interval=host.update_record_temperature(interval)
    carbon=host.accumulate_carbon_totals(prefix.carbon,
        host.CohortCarbonTotals(*interval.integrated_rates.carbon),interval.elapsed)
    traits=host.CanopyTraits(vcmax,83.5,1e6,1.5,.00963,2.43,2.525e-6,host.RATES)
    env=host.LeafEnvironment(record.temperature,record.specific_humidity,record.pressure,
        record.co2_partial_pressure,record.oxygen_partial_pressure,100.,.8,record.coszen,
        record.direct_shortwave,record.diffuse_shortwave)
    geometry=host.prepare_vegetation_radiation(plants,host.DENSITY,host.ALL,host.CROWN,host.AREA,
        .5,host.WIDTHS,host.OPTICS,traits,env,height_mode=3,leaf_mode=2,cohort_pft=cohort_pft,
        cohort_stratum=cohort_stratum,strata=strata,snow_depth=interval.state.cover.depth,
        radiation_clock=prefix.clock,validity_policy=validity_policy)
    soil=interval.state.land.soil
    summary=interval.state.auxiliary.temperature_summary
    day=prepare_site_phenology_day(site,parameters.latitude,day_of_year,parameters.site,
        jnp.atleast_1d(summary.mean),jnp.atleast_1d(geometry.vegetated_fraction),
        soil.liquid/(1000.*host.GRID.thickness),soil.temperature,
        matric_suction(soil.liquid,host.GRID,host.HYDRAULICS),pft_profiles,parameters.max_rooting_index)
    def controller(s):
        def targets(d,el,er,es,active):
            return growth_targets(d,host.ALL._replace(leaf_elongation=el,root_elongation=er,
                stem_elongation=es),height_mode=3,leaf_mode=2,wood_mode=3,active=active)
        return cohort_phenology_from_site(s,day,cohort_pft,parameters.cohort,targets)
    habit=host.map_pft(day.habit,cohort_pft)
    drought=host.map_pft(day.state.drought_status,cohort_pft)
    layer=1 if cohort_stratum is None else jnp.asarray(cohort_stratum)+1
    stage=host.carbon_day_stage(plants,carbon.state,host.prepare(plants).targets,host.TURNOVER,
        .25,1.,layer,(drought.values!=2)&(drought.values!=3),phase_two=True,
        prepare_allocation=host.prepare,growth_allocation=host.grow,grazing=grazing,
        cohort_phenology=controller,deciduous=habit.values!=1,hydraulic_dormant=False)
    ready=(~prefix.failed&day.valid&geometry.valid&jnp.all(habit.valid)&jnp.all(drought.valid)
        &jnp.all(carbon.valid)&jnp.all(stage.valid))
    respiration=None
    if initial.respiration_hold is not None:
        respiration=prepare_respiration_hold(initial.respiration_hold,stage.budget,365.)
        ready=ready&respiration.valid
    patch_npp=None
    if initial.patch_npp is not None:
        if initial.patch_npp.aboveground.shape!=(1,):raise ValueError('environmental example has one complete patch')
        net=net_allocation_from_carbon_stage(stage)
        # This fixed-topology example has one unit-area patch and no newly
        # recruited cohorts. General demographics must supply source counts,
        # patch areas and isnew explicitly rather than inheriting these choices.
        patch_npp=fates_patch_npp(net.value,host.DENSITY,jnp.zeros_like(cohort_pft),jnp.ones(1),
            host.ALL.woody.aboveground_fraction,jnp.zeros_like(cohort_pft,dtype=bool))
        ready=ready&jnp.all(net.valid)&patch_npp.valid
    litter=None;soil_boundary=None;plant_litter_residual=None
    if litter_parameters is not None:
        lp=litter_parameters
        profiles=host.map_pft(pft_profiles,cohort_pft,trailing_axes=1)
        root_depth_valid=jnp.all(jnp.where(jnp.arange(profiles.values.shape[-1])<
            lp.fragmentation.max_rooting_index,True,profiles.values==0.))
        # This experiment's prepare/grow callbacks use shared woody allometry.
        # Mixed woody/grass routing is supported by the pure litter kernel,
        # but requires corresponding host allocation callbacks as well.
        trait_valid=jnp.all(lp.tissue.woody)&jnp.all(jnp.abs(
            lp.tissue.aboveground_fraction-host.ALL.woody.aboveground_fraction)<1e-12)
        returned=0. if stage.herbivory is None else stage.herbivory.litter
        addition=tissue_litter_input(stage.total_litter,host.DENSITY,stage.state.diameter,
            profiles.values,lp.tissue,herbivory_return=returned)
        litter=fragment_litter(initial.litter,addition,lp.fragmentation,
            lp.temperature_scalar,lp.moisture_scalar)
        soil_boundary=soil_litter_boundary(jax.tree.map(lambda x:x[None,...],litter.fragmented),
            jnp.ones(1),lp.decomp_thickness,lp.decomp_id,lp.fragmentation.max_rooting_index,
            lp.wood_cellulose,lp.wood_lignin)
        plant_litter_residual=(jnp.sum(host.DENSITY*(host.carbon_total(stage.state.carbon)
            -host.carbon_total(plants.carbon)+stage.pending_carbon-stage.budget.net))
            +litter_total(litter.state)-litter_total(initial.litter)+jnp.sum(soil_boundary.daily_mass))
        if stage.herbivory is not None:
            plant_litter_residual=plant_litter_residual+jnp.sum(host.DENSITY*stage.herbivory.atmosphere)
        ready=(ready&jnp.all(profiles.valid)&root_depth_valid&trait_valid&litter.valid&soil_boundary.valid
            &jnp.isfinite(plant_litter_residual)&(jnp.abs(plant_litter_residual)<1e-10))
    interval=interval._replace(valid=interval.valid&ready)
    packet=host.finish_clocked_record(interval,prefix.land,stage.state,record,next_record,
        prefix.clock,doalb[-1],vcmax,cohort_pft=cohort_pft,cohort_stratum=cohort_stratum,
        strata=strata,validity_policy=validity_policy,source_snow=source_snow)
    accepted=host.accumulate_clocked_record(prefix,packet)
    full=accepted.state;ledger=full.ledger
    commits=jnp.concatenate((commits,jnp.atleast_1d(accepted.committed)))
    water=host.total_water(full.land.land)-host.total_water(land.land)+ledger.water_loss-ledger.water_input
    heat=(host.land_enthalpy(host.GRID,full.land.land,host.HYDRAULICS.porosity,host.THERMAL)
        -host.land_enthalpy(host.GRID,land.land,host.HYDRAULICS.porosity,host.THERMAL)
        +ledger.energy_output-ledger.energy_input)/86400.
    residual=(host.carbon_total(stage.state.carbon)-host.carbon_total(plants.carbon)
        +host.carbon_total(stage.total_litter)+stage.pending_carbon-stage.budget.net)
    if stage.herbivory is not None:residual=residual+stage.herbivory.consumed
    sw=ledger.thermal_shortwave-ledger.optical_shortwave-ledger.shortwave_area_exchange
    valid=(~full.failed&jnp.all(commits)&(jnp.abs(ledger.elapsed-86400.)<1e-8)
        &jnp.isfinite(water)&(jnp.abs(water)<1e-7)&jnp.isfinite(heat)&(jnp.abs(heat)<1e-4)
        &jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
        &jnp.isfinite(sw)&(jnp.abs(sw)<.0864))
    committed=commit_environmental_site(initial,full.land,stage.state,full.clock,day,valid,
        litter=None if litter is None else litter.state,
        soil_litter_flux=None if soil_boundary is None else soil_boundary.flux,
        respiration_hold=None if respiration is None else respiration.state,patch_npp=patch_npp)
    audit=host.ClockedDayAudit(stage,full.carbon,ledger,water,heat,residual,sw,commits,committed.valid)
    return EnvironmentalDayOutput(committed.state,audit,day,committed.valid,litter,soil_boundary,plant_litter_residual)
