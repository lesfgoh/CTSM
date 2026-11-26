"""Fixed-topology, single-patch source daily vegetation and carbon exports.

This proposal uses the source carbon window, actual cohort/site phenology,
allocation and fragmenting litter. It deliberately rejects unresolved
allocation: pending carbon cannot disappear when the host resets accumulators.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .source_environment_record import prepare_source_site_phenology
from .source_carbon_phase import source_phase_carbon_day
from .source_record_runner import SourceDynamicsCandidate
from .soil_bgc_flux import soil_litter_boundary
from ..biogeophys.root_profiles import map_pft
from ..biogeochem.fates_gas_boundary import prepare_respiration_hold
from ..biogeochem.fates_npp_boundary import net_allocation_from_carbon_stage,fates_patch_npp
from ..biogeochem.litter import tissue_litter_input,fragment_litter,litter_total
from ..biogeochem.turnover import carbon_total
from ..biogeochem.fates_patch_boundary import fates_patch_roots


class SourceLitterParameters(NamedTuple):
    tissue: object
    fragmentation: object
    temperature_scalar: object
    moisture_scalar: object
    decomp_thickness: object
    decomp_id: object
    wood_cellulose: object
    wood_lignin: object


class SourceDailyVegetation(NamedTuple):
    candidate: SourceDynamicsCandidate
    phenology: object
    stage: object
    litter: object
    soil_boundary: object
    pending_carbon: object  # explicit diagnostic, never silently discarded
    plant_litter_residual: object
    valid: object


def prepare_patch_carbon_stage(carbon_window, plants, day, cohort_pft,
        cohort_controller, targets, turnover_parameters, *, growth_fraction=.25,
        priority=1., canopy_layer=1, active=True, **carbon_options):
    """Run daily carbon allocation on the current cohort slots.

    The caller selects the patch's slice of the accepted carbon window.
    Population updates consume the stage in the same slot order.
    """
    habit = map_pft(day.habit, cohort_pft, active=active)
    drought = map_pft(day.state.drought_status, cohort_pft, active=active)
    stage = source_phase_carbon_day(
        carbon_window, plants, targets, turnover_parameters, growth_fraction,
        priority, canopy_layer, (drought.values != 2) & (drought.values != 3),
        active=active, deciduous=habit.values != 1,
        cohort_phenology=lambda s: cohort_controller(s, day), **carbon_options)
    return stage._replace(valid=stage.valid & habit.valid & drought.valid)


def prepare_source_daily_vegetation(initial,proposal,*,latitude,day_of_year,
        site_parameters,patch_canopy_area,grid,hydraulics,pft_root_fraction,
        max_rooting_index,cohort_pft,cohort_controller,targets,turnover_parameters,
        cohort_number,patch_area,isnew,litter_parameters,growth_fraction=.25,
        priority=1.,canopy_layer=1,days_per_year=365.,active=True,cohort_crown_area=None,**carbon_options):
    """Prepare the selected one-patch source dynamics, with explicit geometry.

    cohort_controller(plants,site_day) must produce actual cohort phenology.
    carbon_options holds the actual allometric preparation/growth callbacks,
    selected allocation phases, grazing and hydraulic-dormancy configuration.
    Cohort numbers are individuals; patch_area is m2; their ratio is density.
    Roots/PFT indices are explicit. Multi-patch/demographic remapping remains
    a separate producer rather than inferred from this fixed-topology path.
    The returned candidate is uncommitted; the source record owns publication.
    """
    if initial.litter is None or initial.soil_litter_flux is None:
        raise ValueError('initialize persistent litter and held carbon export')
    if initial.respiration_hold is None or initial.patch_npp is None:
        raise ValueError('initialize respiration and NPP checkpoint fields')
    if initial.patch_npp.aboveground.shape!=(1,) or jnp.shape(patch_canopy_area)!=(1,):
        raise ValueError('one explicitly mapped complete patch required')
    if jnp.ndim(patch_area)!=0:
        raise ValueError('single-patch physical area must be scalar')
    plants=initial.plants
    if any(jnp.shape(x)!=plants.diameter.shape for x in (cohort_number,isnew,cohort_pft)):
        raise ValueError('explicit per-cohort counts/new flags/PFT map required')
    day=prepare_source_site_phenology(initial,proposal,latitude,day_of_year,
        site_parameters,patch_canopy_area,grid,hydraulics,pft_root_fraction,max_rooting_index)
    stage=prepare_patch_carbon_stage(proposal.carbon,plants,day,cohort_pft,
        cohort_controller,targets,turnover_parameters,growth_fraction=growth_fraction,
        priority=priority,canopy_layer=canopy_layer,active=active,**carbon_options)
    hold=prepare_respiration_hold(initial.respiration_hold,stage.budget,days_per_year,active=active)
    net=net_allocation_from_carbon_stage(stage)
    lp=litter_parameters
    npp=fates_patch_npp(net.value,cohort_number,jnp.zeros_like(cohort_pft),
        jnp.atleast_1d(patch_area),lp.tissue.aboveground_fraction,isnew,active=active)
    profiles=map_pft(pft_root_fraction,cohort_pft,trailing_axes=1,active=active)
    patch_roots=None;patch_valid=True
    if initial.patch_roots is not None:
        if cohort_crown_area is None:raise ValueError('source patch export needs actual total cohort crown areas')
        patch_roots=fates_patch_roots(profiles.values,stage.state.carbon.fine_root,cohort_number,
            cohort_crown_area(stage.state),lp.tissue.woody,jnp.zeros_like(cohort_pft),
            jnp.atleast_1d(patch_area),isnew,active=active)
        patch_valid=patch_roots.valid
    density=jnp.asarray(cohort_number)/jnp.asarray(patch_area)
    returned=0. if stage.herbivory is None else stage.herbivory.litter
    addition=tissue_litter_input(stage.total_litter,density,stage.state.diameter,
        profiles.values,lp.tissue,herbivory_return=returned,active=active)
    litter=fragment_litter(initial.litter,addition,lp.fragmentation,
        lp.temperature_scalar,lp.moisture_scalar)
    boundary=soil_litter_boundary(jax.tree.map(lambda x:x[None,...],litter.fragmented),
        jnp.ones(1),lp.decomp_thickness,lp.decomp_id,lp.fragmentation.max_rooting_index,
        lp.wood_cellulose,lp.wood_lignin)
    residual=(jnp.sum(jnp.where(active,density*(carbon_total(stage.state.carbon)
        -carbon_total(plants.carbon)+stage.pending_carbon-stage.budget.net),0.))
        +litter_total(litter.state)-litter_total(initial.litter)+jnp.sum(boundary.daily_mass))
    if stage.herbivory is not None:
        residual=residual+jnp.sum(jnp.where(active,density*stage.herbivory.atmosphere,0.))
    roots_valid=jnp.all(jnp.where(jnp.arange(profiles.values.shape[-1])<
        lp.fragmentation.max_rooting_index,True,profiles.values==0.))
    valid=(proposal.valid&proposal.carbon.due&day.valid
        &jnp.all(stage.valid)&hold.valid&jnp.all(net.valid)&npp.valid&jnp.all(profiles.valid)
        &roots_valid&(lp.fragmentation.max_rooting_index==max_rooting_index)
        &litter.valid&boundary.valid&patch_valid&jnp.isfinite(residual)&(jnp.abs(residual)<1e-10)
        &jnp.isfinite(patch_area)&(patch_area>0.)
        &(day.state.model_date==initial.phenology.model_date+1)
        # New cohorts require source recruitment and seed accounting first.
        &jnp.all(jnp.where(active,~jnp.asarray(isnew,bool),True))
        &jnp.all(jnp.where(active,stage.pending_carbon==0.,True)))
    site=initial._replace(land=proposal.interval.state,plants=stage.state,phenology=day.state,
        litter=litter.state,soil_litter_flux=boundary.flux,respiration_hold=hold.state,patch_npp=npp,patch_roots=patch_roots)
    return SourceDailyVegetation(SourceDynamicsCandidate(site,valid),day,stage,litter,boundary,
        stage.pending_carbon,residual,valid)


def grow_demographic_patch(patch, carbon_window, day, allometry, reproduction,
        turnover_parameters, cohort_controller, *, woody, height_mode, leaf_mode,
        wood_mode, sapwood_mode=1, root_mode=1, storage_mode=1):
    """Apply source allometric correction and allocation to one cohort group.

    The caller maps PFT traits to cohort slots. The static woody selection
    applies to the group, while trim and leaf-to-root ratio come from the
    inventory and elongations come from the current phenology stage.
    """
    from ..biogeochem.allometry import height_allometry
    from ..biogeochem.diameter import prepare_allometric_allocation
    from ..biogeochem.growth import allocate_phase_three

    cohorts = patch.cohorts
    active = cohorts.active
    ratio = jnp.where(active & (cohorts.leaf_to_root_ratio > 0.),
                      cohorts.leaf_to_root_ratio, 1.)
    traits = allometry._replace(canopy_trim=cohorts.canopy_trim, root_to_leaf=1. / ratio)
    modes = dict(height_mode=height_mode, leaf_mode=leaf_mode, wood_mode=wood_mode,
                 sapwood_mode=sapwood_mode, root_mode=root_mode, storage_mode=storage_mode)

    def current(plants):
        phenology = plants.phenology
        return traits._replace(leaf_elongation=phenology.leaf_elongation,
            root_elongation=phenology.root_elongation, stem_elongation=phenology.stem_elongation)

    def prepare(plants):
        p = current(plants)
        return prepare_allometric_allocation(plants, p.height, p.leaf, p.woody,
            p.canopy_trim, p.crown_reduction, p.leaf_elongation, p.root_elongation,
            p.stem_elongation, p.root_to_leaf, p.storage_cushion,
            woody=woody, active=active, **modes)

    def grow(plants, balance):
        return allocate_phase_three(plants, current(plants), reproduction, balance,
                                    plants.phenology.status, active=active, **modes)

    stage = prepare_patch_carbon_stage(carbon_window, cohorts.plants, day,
        cohorts.pft, cohort_controller, None, turnover_parameters, active=active,
        canopy_layer=cohorts.canopy_layer, phase_two=True,
        prepare_allocation=prepare, growth_allocation=grow)
    height = height_allometry(stage.state.diameter, traits.height, mode=height_mode,
                              active=active)
    valid = stage.valid & height.valid & jnp.where(active,
        jnp.isfinite(cohorts.leaf_to_root_ratio) & (cohorts.leaf_to_root_ratio > 0.), True)
    return stage._replace(valid=valid), jnp.where(active, height.value, cohorts.height)
