"""Two-day evolving vegetation + shared soil/snow/pond heat/water trajectory.

Synthetic warm forcing, fixed cohorts/PFTs/phenology, prescribed neutral
atmospheric profiles. Canopy T/q, soil state, carbon and crown geometry evolve.
"""
import argparse
from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from vegetation_feedback import (ALL,CROWN,AREA,WIDTHS,DENSITY,INITIAL as PLANTS,REPRO,TURNOVER,
    MAINTENANCE,OPTICS,RATES,prepare,grow)
from hydrologic_cycle import GRID,HYDRAULICS,THERMAL,INITIAL_STORES,INTERCEPTION,AQUIFER
from gpu_ctsm.driver.vegetation_canopy import CanopyTraits,LeafEnvironment,prepare_vegetation_radiation
from gpu_ctsm.driver.vegetated_land import VegetationExchangeParameters,prepare_vegetated_land,vegetated_land_physiology
from gpu_ctsm.biogeophys.root_profiles import source_root_profile,prepare_pft_root_boundary,map_pft
from gpu_ctsm.biogeophys.aerodynamics import AerodynamicParameters
from gpu_ctsm.biogeochem.allometry import allometric_targets
from gpu_ctsm.biogeochem.respiration import storage_respiration_reduction,plant_maintenance_respiration
from gpu_ctsm.biogeochem.carbon_balance import accumulate_carbon_totals
from gpu_ctsm.biogeochem.turnover import carbon_total
from gpu_ctsm.state.carbon import CohortCarbonRates,CohortCarbonTotals,DailyCarbonState
from gpu_ctsm.driver.carbon_day import carbon_day_stage
from gpu_ctsm.state.evolving_land import EvolvingLandState
from gpu_ctsm.state.snow_cover import SnowCoverState
from gpu_ctsm.biogeophys.snow_cover import SnowCoverParameters
from gpu_ctsm.driver.evolving_land import evolving_land_step,EvolvingCoverParameters
from gpu_ctsm.driver.evolving_interval import evolving_interval_step,interval_proposal
from gpu_ctsm.driver.radiation_clock import commit_clocked_interval
from gpu_ctsm.driver.land import LandForcing,land_enthalpy
from gpu_ctsm.driver.water_cycle import total_water
from gpu_ctsm.driver.forcing import ForcingPolicy,prepare_arrays
from gpu_ctsm.state.hydrology import SnowLayers
from gpu_ctsm.driver.ground_radiation import CachedRadiationInputs
from gpu_ctsm.driver.snow_record import prepare_record_snow_optics,commit_evolving_snow_interval
from gpu_ctsm.driver.vegetation_snow_record import (vegetation_snow_rates,vegetation_snow_rate_template,
    vegetation_record_rates,vegetation_record_rate_template,surface_shortwave_record_rates)
from gpu_ctsm.driver.clocked_carbon_day import initialize_clocked_carbon_day,accumulate_clocked_record
from gpu_ctsm.state.vegetation import VegetationMemory
from gpu_ctsm.biogeochem.running_summary import update_fixed_window
from gpu_ctsm.driver.deferred_non_aquifer_record import (DeferredRecordRates,
    deferred_non_aquifer_proposal,finish_deferred_non_aquifer_record)

from gpu_ctsm.driver.deferred_groundwater_record import (DeferredGroundwaterRates,
    deferred_groundwater_proposal, finish_deferred_groundwater_record)

EXCHANGE=VegetationExchangeParameters(.04,.1,.67,.01,AerodynamicParameters(.01,13.,.45,.004))
COVER=EvolvingCoverParameters(.05,SnowCoverParameters(.1,2.,100.))
TEMPLATE=CohortCarbonRates(*(jnp.zeros(2) for _ in range(3)))
# Two distinct PFTs; the first reproduces the prior prescribed profile.
PFT_ROOTS=jnp.stack((source_root_profile(GRID.interfaces,7.,1.,mode=3).fractions,
    source_root_profile(GRID.interfaces,.976,mode=1).fractions))
PFT_IDS=jnp.array([0,1])
CLOSING=jnp.array([-150000.,-80000.]);OPENING=jnp.array([-500.,-1000.])
LAND=EvolvingLandState(INITIAL_STORES,SnowCoverState(0.,0.,0.,0.),0.,False,jnp.zeros(2))


def records():
    n=48;time=900.+1800.*jnp.arange(n)
    solar=jnp.maximum(0.,jnp.sin(2.*jnp.pi*(time/86400.-.25)))*600.
    fields=dict(temperature=jnp.where(solar>0.,300.,295.),pressure=jnp.full(n,101325.),
        specific_humidity=jnp.full(n,.014),wind=jnp.full(n,3.),height=jnp.full(n,30.),
        shortwave=solar,precipitation=jnp.zeros(n))
    policy=ForcingPolicy('UTC',0.,'provided_declination',.5,.5,'provided',None,400.,'zero')
    return prepare_arrays(time,fields,0.,0.,policy,longwave=jnp.where(solar>0.,400.,360.),declination=jnp.zeros(n))



class VegetatedColumn(NamedTuple):
    grid: object
    hydraulics: object
    thermal: object
    hydrologic_layers: int | None = None
    bedrock: object = None


EXAMPLE_COLUMN = VegetatedColumn(GRID, HYDRAULICS, THERMAL)


class VegetatedCanopy(NamedTuple):
    allometry: object
    crown: object
    area: object
    widths: object
    optics: object
    traits: object
    height_mode: int
    leaf_mode: int


def integrate(land,plants,record,vcmax=50.,pft_profiles=PFT_ROOTS,cohort_pft=PFT_IDS,
        cohort_stratum=None,strata=1,radiation_clock=None,snow_depth=0.,max_attempts=32,validity_policy='strict',
        phase_change_model=None,source_snow=None,record_seconds=1800.,non_aquifer_parameters=None,perched_parameters=None,
        record_journals=False,patch=None,spread=.5,column=EXAMPLE_COLUMN,canopy=None,
        differentiate=True,topmodel_parameters=None, groundwater_parameters=None):
    grid, hydraulics, thermal, hydrologic_layers, bedrock = column
    source_mode=source_snow is not None
    if source_mode and (radiation_clock is None or radiation_clock.snow is None):
        raise ValueError('source snow requires a SNICAR radiation clock')
    if source_mode and phase_change_model!='clapp_hornberger':
        raise ValueError('source snow requires clapp_hornberger phase')
    aquifer = groundwater_parameters is not None
    deferred=non_aquifer_parameters is not None
    if aquifer and (deferred or source_mode):
        raise ValueError('deferred aquifer host requires the snow-free aquifer branch')
    if deferred and perched_parameters is None:raise ValueError('non-aquifer host needs explicit perched parameters')
    if canopy is None:
        traits=CanopyTraits(vcmax,83.5,1e6,1.5,.00963,2.43,2.525e-6,RATES)
        canopy=VegetatedCanopy(ALL,CROWN,AREA,WIDTHS,OPTICS,traits,3,2)
    allometry,crown,area,widths,optics,traits,height_mode,leaf_mode=canopy
    density, active = DENSITY, True
    patch_valid = jnp.array(True)
    if patch is not None:
        cohorts = patch.cohorts
        plants = cohorts.plants
        active = patch.active & cohorts.active
        density = cohorts.number / jnp.where(patch.area > 0., patch.area, 1.)
        cohort_pft = cohorts.pft
        cohort_stratum = cohorts.canopy_layer - 1
        patch_valid = (patch.active & jnp.isfinite(patch.area) & (patch.area > 0.)
            & (patch.layers >= 1) & (patch.layers <= strata)
            & jnp.all(jnp.where(active, (cohort_stratum >= 0)
                              & (cohort_stratum < patch.layers), True)))
        phenology = plants.phenology
        allometry = allometry._replace(canopy_trim=cohorts.canopy_trim,
            leaf_elongation=phenology.leaf_elongation,
            root_elongation=phenology.root_elongation,
            stem_elongation=phenology.stem_elongation)
    targets=allometric_targets(plants.diameter,allometry.height,allometry.leaf,1.,0.,1.,1.,1.2,.5,
        height_mode=height_mode,leaf_mode=leaf_mode,active=active)
    reduction=storage_respiration_reduction(plants.carbon.storage,targets.flushed_leaf,.5,.8,active=active)
    zero = jnp.zeros_like(plants.diameter)
    carbon_template = CohortCarbonRates(zero, zero, zero) if patch is not None else TEMPLATE
    def advance(old,elapsed,dt):
        previous_g=old.auxiliary if radiation_clock is None else old.auxiliary.conductance
        if patch is not None and radiation_clock is not None:
            previous_g = jnp.where(elapsed == 0., patch.cohorts.memory.conductance, previous_g)
        boundary=lambda soil:prepare_pft_root_boundary(grid,soil,hydraulics,pft_profiles,CLOSING,OPENING,
            cohort_pft,previous_g,hydrologic_layers=hydrologic_layers,active_cohort=active)
        root_receipt = boundary(old.land.soil) if (radiation_clock is not None
            and old.auxiliary.pft_water_stress is not None) else None
        problem=prepare_vegetated_land(plants,density,allometry,crown,area,spread,widths,optics,traits,record,
            old.land.soil.temperature[0],record.specific_humidity,old.land.canopy,dt,EXCHANGE,
            height_mode=height_mode,leaf_mode=leaf_mode,active=active,cohort_pft=cohort_pft,cohort_stratum=cohort_stratum,strata=strata,
            snow_depth=old.cover.depth if source_mode else snow_depth,
            radiation_clock=radiation_clock,validity_policy=validity_policy,
            resolved_snow=(jnp.any(old.land.snow.water>0.,axis=-1) if isinstance(old.land.snow,SnowLayers)
                else old.land.snow.water>0.)&~old.unresolved_snow)
        def physiology(t,q,rb,stress):
            return vegetated_land_physiology(problem,traits,t,q,rb,stress,reduction.factor,tolerance_pa=1e-6)
        forcing=LandForcing(record.precipitation,0.,record.temperature,record.wind,
            jnp.sum(problem.radiation.patch_shortwave.ground_absorbed))
        # Physical-substep broadband history receipt: atmospheric incident from
        # the record, reflected/absorbed read from the actual patch response.
        shortwave_fluxes=surface_shortwave_record_rates(
            record.direct_shortwave,record.diffuse_shortwave,
            problem.radiation.patch_shortwave, geometry=problem.radiation.radiation_geometry)
        source_options={} if not source_mode else dict(source_topology_parameters=source_snow.topology,
            cached_radiation=CachedRadiationInputs(radiation_clock,record.direct_shortwave,record.diffuse_shortwave),
            ground_budget_policy='source',radiation_validity_policy=validity_policy)
        if topmodel_parameters is not None:
            source_options['topmodel_parameters'] = topmodel_parameters
        if aquifer:
            source_options.update(groundwater_parameters=groundwater_parameters,
                                  defer_groundwater_drainage=True, redistribute_soil_deficit=True)
        if deferred:
            source_options.update(non_aquifer_parameters=non_aquifer_parameters,perched_parameters=perched_parameters)
            source_options.update({'defer_record_drainage':True} if source_mode else {'defer_non_aquifer_drainage':True})
        out=evolving_land_step(grid,old,hydraulics,thermal,forcing,problem.energy_inputs,problem.transfer,
            physiology,None,None,None,dt,INTERCEPTION,AQUIFER,COVER,None if source_mode else problem.ground_shortwave,
            jnp.array([.96,.99,.97]),phase_change_model=phase_change_model,hydrologic_layers=hydrologic_layers,bedrock=bedrock,mosaic=problem.mosaic,root_boundary=boundary if root_receipt is None else root_receipt,
            expected_ground_shortwave=(forcing.ground_shortwave if not source_mode and radiation_clock is not None
                and radiation_clock.ground is not None else None),
            **source_options)
        canopy=out.land.canopy.canopy
        memory=canopy.cohorts.conductance_leaf_area
        if radiation_clock is not None:
            previous=old.auxiliary
            memory=VegetationMemory(memory,out.land.water.interception.snow_cover_fraction,
                None if previous.temperature is None else out.land.canopy.energy.temperature,
                previous.temperature_summary,
                None if root_receipt is None else root_receipt.pft_stress)
        out=out._replace(state=out.state._replace(auxiliary=memory))
        mr=plant_maintenance_respiration(plants.carbon.sapwood,plants.carbon.fine_root,
            canopy.cohorts.dark_respiration,out.land.canopy.energy.temperature,
            old.land.soil.temperature[:hydrologic_layers],map_pft(pft_profiles[..., :hydrologic_layers],cohort_pft,trailing_axes=1,active=active).values,reduction.factor,MAINTENANCE,active=active)
        rates=CohortCarbonRates(canopy.cohorts.gpp,mr.total,mr.nitrogen_fixation)
        if source_mode:rates=vegetation_snow_rates(out,rates,shortwave_fluxes=shortwave_fluxes)
        elif record_journals:rates=vegetation_record_rates(out,rates,shortwave_fluxes=shortwave_fluxes)
        proposal=interval_proposal(out,forcing,rates=rates)
        if aquifer:
            adapted = deferred_groundwater_proposal(out.state, out.land,
                proposal.water_input, proposal.water_loss, land.land.aquifer, dt,
                rates=proposal.rates)
            proposal = adapted._replace(valid=adapted.valid & proposal.valid)
        elif deferred:
            adapted=deferred_non_aquifer_proposal(out.state,out.land,proposal.water_input,
                proposal.water_loss,land.land.aquifer.water_table_depth,rates=rates)
            proposal=adapted._replace(valid=adapted.valid&proposal.valid)
        return proposal._replace(valid=proposal.valid&patch_valid&problem.valid&jnp.all(mr.valid)&jnp.all(reduction.valid))
    energy=lambda s:land_enthalpy(grid,s.land,hydraulics.porosity,thermal,
        hydrologic_layers=hydrologic_layers,bedrock=bedrock)
    rates=vegetation_snow_rate_template(land,carbon_template,
        hydrologic_layers=hydrologic_layers) if source_mode else carbon_template
    if record_journals and not source_mode:
        rates=vegetation_record_rate_template(land,carbon_template,hydrologic_layers=hydrologic_layers)
    endpoint = None
    if aquifer:
        rates = DeferredGroundwaterRates(0., 0., 0., 0., 0., rates)
        endpoint = advance(land, 0., jnp.minimum(900., record_seconds)).endpoint
    elif deferred:
        rates=DeferredRecordRates(0.,0.,rates)
        endpoint=advance(land,0.,jnp.minimum(900.,record_seconds)).endpoint
    out=evolving_interval_step(advance,land,record_seconds,energy,maximum_timestep=900.,minimum_timestep=30.,
        max_attempts=max_attempts,rate_template=rates,endpoint_template=endpoint,
        differentiate=differentiate)
    if aquifer:
        completed = finish_deferred_groundwater_record(land, out, record_seconds,
            grid, hydraulics, thermal, groundwater_parameters, phase_change_model=phase_change_model,
            hydrologic_layers=hydrologic_layers, bedrock=bedrock)
        out = completed.interval._replace(integrated_rates=completed.interval.integrated_rates.vegetation)
    elif deferred:
        completed=finish_deferred_non_aquifer_record(land,out,record_seconds,grid,hydraulics,thermal,
            non_aquifer_parameters,perched_parameters,hydrologic_layers=hydrologic_layers,bedrock=bedrock)
        out=completed.interval._replace(integrated_rates=completed.interval.integrated_rates.vegetation)
    return out


def integrate_patches(land, patches, record, clock, *, site_area, spread=.5,
        vcmax=50., pft_profiles=PFT_ROOTS, canopy_config=None, column=EXAMPLE_COLUMN,
        record_seconds=1800., max_attempts=32, validity_policy='strict',
        non_aquifer_parameters=None, perched_parameters=None, differentiate=True,
        canopy_temperature_bounds=None, topmodel_parameters=None, groundwater_parameters=None,
        phase_change_model="clapp_hornberger"):
    """Advance patch-resolved FATES physiology over one snow-free column.

    canopy_temperature_bounds is an explicit numerical window for the
    built-in canopy energy solve; None keeps the solver default.
    """
    from gpu_ctsm.driver.fractional_land import FractionalCanopyPatches

    grid, hydraulics, thermal, hydrologic_layers, bedrock = column
    slots = jnp.arange(patches.active.size)
    if clock.geometry.nrad.ndim != 3 or clock.geometry.nrad.shape[0] != slots.size:
        raise ValueError('radiation clock must match the patch capacity')
    if getattr(land.auxiliary, 'canopy_water', None) is None:
        raise ValueError('initialize patch vegetation memory before integration')
    aquifer = groundwater_parameters is not None
    deferred = non_aquifer_parameters is not None
    if aquifer and deferred:
        raise ValueError('select one drainage branch')
    if deferred and perched_parameters is None:
        raise ValueError('non-aquifer host needs explicit perched parameters')
    weights = jnp.where(patches.active, patches.area / site_area, 0.)
    fallback = jnp.argmax(patches.active)
    default = VegetatedCanopy(ALL, CROWN, AREA, WIDTHS, OPTICS,
        CanopyTraits(vcmax, 83.5, 1e6, 1.5, .00963, 2.43, 2.525e-6, RATES), 3, 2)

    def advance(old, elapsed, dt):
        memory = old.auxiliary

        def prepare_local(slot):
            source = jnp.where(patches.active[slot], slot, fallback)
            patch = jax.tree.map(lambda x: x[source], patches)
            cohorts = patch.cohorts
            plants = cohorts.plants
            active = cohorts.active
            config = default if canopy_config is None else canopy_config(patch)
            traits = config.traits
            phenology = plants.phenology
            allometry = config.allometry._replace(canopy_trim=cohorts.canopy_trim,
                leaf_elongation=phenology.leaf_elongation, root_elongation=phenology.root_elongation,
                stem_elongation=phenology.stem_elongation)
            lagged = jnp.where(elapsed == 0., cohorts.memory.conductance, memory.conductance[source])
            root = prepare_pft_root_boundary(grid, old.land.soil, hydraulics,
                pft_profiles, CLOSING, OPENING, cohorts.pft, lagged,
                hydrologic_layers=hydrologic_layers, active_cohort=active)
            local_clock = clock._replace(
                geometry=jax.tree.map(lambda x: x[source], clock.geometry),
                response=jax.tree.map(lambda x: x[source], clock.response))
            storage = jax.tree.map(lambda x: x[source], memory.canopy_water)
            problem = prepare_vegetated_land(plants, cohorts.number / jnp.where(patch.area > 0., patch.area, 1.),
                allometry, config.crown, config.area, spread, config.widths, config.optics, traits,
                record, old.land.soil.temperature[0], record.specific_humidity, storage, dt, EXCHANGE,
                height_mode=config.height_mode, leaf_mode=config.leaf_mode, active=active,
                cohort_pft=cohorts.pft, cohort_stratum=cohorts.canopy_layer - 1,
                strata=clock.geometry.nrad.shape[-2], radiation_clock=local_clock,
                validity_policy=validity_policy, resolved_snow=False)
            targets = allometric_targets(plants.diameter, allometry.height, allometry.leaf,
                1., 0., 1., 1., 1.2, .5, height_mode=config.height_mode,
                leaf_mode=config.leaf_mode, active=active)
            reduction = storage_respiration_reduction(plants.carbon.storage, targets.flushed_leaf,
                .5, .8, active=active)
            return problem, root, traits, reduction

        problems, roots, traits, reduction = jax.vmap(prepare_local)(slots)

        def select(tree, slot):
            return jax.tree.map(lambda x: x[slot], tree)

        def prepare_patch(slot):
            problem = select(problems, slot)
            guess = problem.energy_inputs.air_temperature
            if memory.temperature is not None:
                guess = jnp.where(patches.active[slot], memory.temperature[slot], guess)
            return (problem.energy_inputs, problem.transfer, problem.mosaic, select(roots, slot),
                    guess, problem.ground_shortwave)

        def physiology(slot, t, q, rb, stress):
            return vegetated_land_physiology(select(problems, slot), select(traits, slot),
                t, q, rb, stress, reduction.factor[slot], tolerance_pa=1e-6)

        def reduce(value):
            return jnp.sum(weights * jnp.where(patches.active, value, 0.))

        shortwave = reduce(jnp.sum(problems.radiation.patch_shortwave.ground_absorbed, axis=-1))
        # Incident is atmospheric; reflected and absorbed are area-weighted from
        # the accepted physical patch response over active patches.
        shortwave_fluxes = surface_shortwave_record_rates(
            record.direct_shortwave, record.diffuse_shortwave,
            problems.radiation.patch_shortwave,
            geometry=problems.radiation.radiation_geometry, weight=weights)
        forcing = LandForcing(record.precipitation, 0., record.temperature, record.wind, shortwave)
        options = {}
        if topmodel_parameters is not None:
            options['topmodel_parameters'] = topmodel_parameters
        if canopy_temperature_bounds is not None:
            options['canopy_temperature_bounds'] = canopy_temperature_bounds
        if aquifer:
            options.update(groundwater_parameters=groundwater_parameters,
                           defer_groundwater_drainage=True, redistribute_soil_deficit=True)
        if deferred:
            options.update(non_aquifer_parameters=non_aquifer_parameters,
                perched_parameters=perched_parameters, defer_non_aquifer_drainage=True)
        patch_inputs = FractionalCanopyPatches(weights, memory.canopy_water, prepare_patch, physiology)
        out = evolving_land_step(grid, old, hydraulics, thermal, forcing,
            select(problems.energy_inputs, fallback), select(problems.transfer, fallback),
            None, None, None, None, dt, INTERCEPTION, AQUIFER, COVER, None,
            jnp.array([.96, .99, .97]), phase_change_model=phase_change_model,
            hydrologic_layers=hydrologic_layers, bedrock=bedrock, patches=patch_inputs,
            expected_ground_shortwave=shortwave if clock.ground is not None else None, **options)
        solved = out.land.canopy
        active = patches.active[:, None] & patches.cohorts.active
        cohorts = patches.cohorts
        mr = plant_maintenance_respiration(cohorts.plants.carbon.sapwood, cohorts.plants.carbon.fine_root,
            solved.canopy.cohorts.dark_respiration, solved.energy.temperature[:, None],
            old.land.soil.temperature[:hydrologic_layers],
            map_pft(pft_profiles[..., :hydrologic_layers], cohorts.pft, trailing_axes=1, active=active).values,
            reduction.factor, MAINTENANCE, active=active)
        rates = CohortCarbonRates(jnp.where(active, solved.canopy.cohorts.gpp, 0.), mr.total, mr.nitrogen_fixation)
        memory = out.state.auxiliary._replace(
            conductance=jnp.where(active, solved.canopy.cohorts.conductance_leaf_area, 0.),
            temperature=None if memory.temperature is None else jnp.where(
                patches.active, jnp.where(out.land.canopy_fraction > 0.,
                    solved.energy.temperature, problems.energy_inputs.air_temperature),
                memory.temperature),
            pft_water_stress=None if memory.pft_water_stress is None else jnp.where(
                patches.active[:, None], roots.pft_stress, 0.))
        out = out._replace(state=out.state._replace(auxiliary=memory))
        proposal = interval_proposal(out, forcing, rates=vegetation_record_rates(
            out, rates, shortwave_fluxes=shortwave_fluxes))
        if aquifer:
            adapted = deferred_groundwater_proposal(out.state, out.land,
                proposal.water_input, proposal.water_loss, land.land.aquifer, dt,
                rates=proposal.rates)
            proposal = adapted._replace(valid=adapted.valid & proposal.valid)
        elif deferred:
            adapted = deferred_non_aquifer_proposal(out.state, out.land, proposal.water_input,
                proposal.water_loss, land.land.aquifer.water_table_depth, rates=proposal.rates)
            proposal = adapted._replace(valid=adapted.valid & proposal.valid)
        valid = jnp.all(~patches.active | (problems.valid & roots.valid))
        valid &= jnp.all(~active | (mr.valid & reduction.valid))
        return proposal._replace(valid=proposal.valid & valid)

    zeros = jnp.zeros_like(patches.cohorts.number)
    rates = vegetation_record_rate_template(land, CohortCarbonRates(zeros, zeros, zeros),
                                            hydrologic_layers=hydrologic_layers)
    endpoint = None
    if aquifer:
        rates = DeferredGroundwaterRates(0., 0., 0., 0., 0., rates)
        endpoint = advance(land, 0., jnp.minimum(900., record_seconds)).endpoint
    elif deferred:
        rates = DeferredRecordRates(0., 0., rates)
        endpoint = advance(land, 0., jnp.minimum(900., record_seconds)).endpoint
    energy = lambda state: land_enthalpy(grid, state.land, hydraulics.porosity, thermal,
        hydrologic_layers=hydrologic_layers, bedrock=bedrock)
    out = evolving_interval_step(advance, land, record_seconds, energy, maximum_timestep=900.,
        minimum_timestep=30., max_attempts=max_attempts, rate_template=rates, endpoint_template=endpoint,
        differentiate=differentiate)
    if aquifer:
        completed = finish_deferred_groundwater_record(land, out, record_seconds,
            grid, hydraulics, thermal, groundwater_parameters, phase_change_model=phase_change_model,
            hydrologic_layers=hydrologic_layers, bedrock=bedrock)
        out = completed.interval._replace(integrated_rates=completed.interval.integrated_rates.vegetation)
    elif deferred:
        completed = finish_deferred_non_aquifer_record(land, out, record_seconds, grid, hydraulics,
            thermal, non_aquifer_parameters, perched_parameters, hydrologic_layers=hydrologic_layers, bedrock=bedrock)
        out = completed.interval._replace(integrated_rates=completed.interval.integrated_rates.vegetation)
    return out


def integrate_with_clock(land,plants,record,next_record,clock,doalb,vcmax=50.,*,
        pft_profiles=PFT_ROOTS,cohort_pft=PFT_IDS,cohort_stratum=None,strata=1,
        snow_depth=0.,next_snow_depth=None,next_optics=OPTICS,max_attempts=128,validity_policy='strict',next_ground=None,
        phase_change_model=None,source_snow=None,record_seconds=1800.,non_aquifer_parameters=None,perched_parameters=None):
    """One host record using committed optics; atomically prepare the next.

    The land auxiliary must be VegetationMemory. doalb and next_record's
    zenith are externally supplied host-clock inputs. The selected example
    holds vegetation, shared ground optical properties and snow depth fixed
    during a host interval. Optional next inputs are explicit; this is not a
    replacement for CTSM's full ground-snow albedo and solar scheduler.

    Optional source_snow=SnowRecordParameters selects evolving source snow
    geometry, held SNICAR layer heating and record grain/RT preparation.
    Initialize EvolvingSnowMemory and a fixed-capacity SNICAR clock first.
    Returned integrated_rates then has carbon, snow and shortwave fields;
    consume carbon only after committed=True. Both SW journals are retained.
    This synthetic example treats precipitation as rain; historical phase
    partition and forcing policies remain an explicit host responsibility.
    """
    if not isinstance(land.auxiliary,VegetationMemory):
        raise ValueError('clocked land requires VegetationMemory in auxiliary')
    if source_snow is not None and next_ground is not None:
        raise ValueError('source snow prepares next ground optics')
    out=integrate(land,plants,record,vcmax,pft_profiles,cohort_pft,cohort_stratum,strata,clock,snow_depth,
        max_attempts,validity_policy,phase_change_model,source_snow,record_seconds,
        non_aquifer_parameters,perched_parameters)
    out=update_record_temperature(out)
    return finish_clocked_record(out,land,plants,record,next_record,clock,doalb,vcmax,
        cohort_pft=cohort_pft,cohort_stratum=cohort_stratum,strata=strata,snow_depth=snow_depth,
        next_snow_depth=next_snow_depth,next_optics=next_optics,validity_policy=validity_policy,
        next_ground=next_ground,source_snow=source_snow)


def update_record_temperature(interval):
    """Source running mean updates once from the last ACCEPTED host-record T."""
    memory=interval.state.auxiliary
    if memory.temperature_summary is None:return interval
    if memory.temperature is None:raise ValueError('initialize accepted canopy temperature with its summary')
    summary=update_fixed_window(memory.temperature_summary,memory.temperature)
    valid=summary.valid&jnp.isfinite(memory.temperature)&(memory.temperature>0.)&\
        (jnp.abs(interval.elapsed-summary.state.definition.update_period)<1e-8)
    state=interval.state._replace(auxiliary=memory._replace(temperature_summary=summary.state))
    return interval._replace(state=state,valid=interval.valid&valid)


def finish_clocked_record(out,land,plants,record,next_record,clock,doalb,vcmax=50.,*,
        cohort_pft=PFT_IDS,cohort_stratum=None,strata=1,snow_depth=0.,next_snow_depth=None,
        next_optics=OPTICS,validity_policy='strict',next_ground=None,source_snow=None,patch=None,spread=.5,
        column=EXAMPLE_COLUMN,canopy=None,patches=None,canopy_config=None):
    """Post-physics optics/commit; daily hosts may apply dynamics BEFORE this.

    out is an uncommitted completed interval with the host-record temperature
    summary proposal already updated. plants is the post-dynamics candidate
    at midnight, otherwise the same plant state used during the record.
    land/clock are the start-of-record checkpoint for atomic rollback.
    """
    if source_snow is not None and next_ground is not None:
        raise ValueError('source snow prepares next ground optics')
    if canopy is None:
        traits=CanopyTraits(vcmax,83.5,1e6,1.5,.00963,2.43,2.525e-6,RATES)
        canopy=VegetatedCanopy(ALL,CROWN,AREA,WIDTHS,OPTICS,traits,3,2)
    allometry,crown,area,widths,optics,traits,height_mode,leaf_mode=canopy
    env=LeafEnvironment(record.temperature,record.specific_humidity,record.pressure,record.co2_partial_pressure,
        record.oxygen_partial_pressure,100.,.8,record.coszen,record.direct_shortwave,record.diffuse_shortwave)
    depth = (out.state.cover.depth if source_snow is not None else
             snow_depth if next_snow_depth is None else next_snow_depth)
    if patches is not None:
        from gpu_ctsm.driver.vegetation_canopy import prepare_patch_vegetation_radiation

        if patch is not None or source_snow is not None:
            raise ValueError('batched patch optics require a shared snow-free column')
        if clock.geometry.nrad.ndim != 3 or clock.geometry.nrad.shape[0] != patches.active.size:
            raise ValueError('radiation clock must match the patch capacity')
        if callable(next_ground):
            next_ground = next_ground(out.state, next_record)
        if next_ground is None:
            next_ground = clock.ground
        snow_cover = jnp.broadcast_to(out.state.auxiliary.snow_cover, patches.active.shape)

        def patch_optics(current, intercepted):
            config = canopy if canopy_config is None else canopy_config(current)
            optical_traits = next_optics if canopy_config is None else config.optics
            geometry = prepare_patch_vegetation_radiation(
                current, config.allometry, config.crown, config.area, spread,
                config.widths, optical_traits, config.traits, env, strata=strata,
                height_mode=config.height_mode, leaf_mode=config.leaf_mode,
                snow_depth=depth, geometry_only=True)
            candidate = geometry.geometry._replace(
                coszen=next_record.coszen, canopy_snow=intercepted)
            if next_ground is not None:
                candidate = candidate._replace(ground_albedo_direct=next_ground.direct,
                    ground_albedo_diffuse=next_ground.diffuse)
            return candidate, geometry.valid

        candidate, valid = jax.vmap(patch_optics)(patches, snow_cover)
        return commit_clocked_interval(out, land, clock, candidate, doalb,
            candidate_valid=valid, validity_policy=validity_policy, ground=next_ground)
    if patch is None:
        prepared = prepare_vegetation_radiation(
            plants, DENSITY, allometry, crown, area, spread, widths, optics, traits, env,
            height_mode=height_mode, leaf_mode=leaf_mode, cohort_pft=cohort_pft,
            cohort_stratum=cohort_stratum, strata=strata, snow_depth=depth,
            radiation_clock=clock, validity_policy=validity_policy)
    else:
        from gpu_ctsm.driver.vegetation_canopy import prepare_patch_vegetation_radiation

        prepared = prepare_patch_vegetation_radiation(
            patch, allometry, crown, area, spread, widths, optics, traits, env,
            height_mode=height_mode, leaf_mode=leaf_mode, strata=strata, snow_depth=depth,
            geometry_only=True)
    geometry = prepared.radiation_geometry if patch is None else prepared.geometry
    snow_proposal=None
    if source_snow is not None:
        if next_snow_depth is not None:raise ValueError('source snow supplies next snow depth')
        p=source_snow
        snow_proposal=prepare_record_snow_optics(out,column.grid,p.soil_color,next_record.coszen,record.temperature,
            p.grain_fits,p.grain_parameters,p.radiation_tables,shape=p.shape,bc_internal=p.bc_internal,
            dust_internal=p.dust_internal,snow_integrals=out.integrated_rates.snow,
            subgrid_fluxes=clock.ground.subgrid_fluxes,validity_policy=validity_policy)
        next_ground=snow_proposal.ground
    if callable(next_ground):next_ground=next_ground(out.state,next_record)
    if clock.ground is not None:
        next_ground=clock.ground if next_ground is None else next_ground
        next_optics=next_optics._replace(ground_albedo_direct=next_ground.direct,
            ground_albedo_diffuse=next_ground.diffuse)
    candidate=geometry._replace(coszen=next_record.coszen,canopy_snow=out.state.auxiliary.snow_cover,
        leaf_reflectance=next_optics.leaf_reflectance,stem_reflectance=next_optics.stem_reflectance,
        leaf_transmittance=next_optics.leaf_transmittance,stem_transmittance=next_optics.stem_transmittance,
        orientation=next_optics.orientation,clumping=next_optics.clumping,
        ground_albedo_direct=next_optics.ground_albedo_direct,ground_albedo_diffuse=next_optics.ground_albedo_diffuse)
    if source_snow is not None:
        return commit_evolving_snow_interval(out,land,clock,candidate,doalb,snow_proposal,
            candidate_valid=prepared.valid,validity_policy=validity_policy)
    return commit_clocked_interval(out,land,clock,candidate,doalb,candidate_valid=prepared.valid,
        validity_policy=validity_policy,ground=next_ground)


class DayAudit(NamedTuple):
    gross: jax.Array
    net: jax.Array
    litter: jax.Array
    pending: jax.Array
    carbon_residual: jax.Array
    water_residual: jax.Array
    energy_residual: jax.Array
    accepted: jax.Array
    valid: jax.Array
    water_input: jax.Array  # integrated mm
    water_loss: jax.Array
    energy_input: jax.Array  # integrated J/m2
    energy_output: jax.Array


def advance_day(land,plants,forcing,vcmax=50.,pft_profiles=PFT_ROOTS,cohort_pft=PFT_IDS,
        cohort_stratum=None,strata=1):
    def step(carry,record):
        land,buffer,water,energy,accepted,valid,win,wloss,ein,eout=carry
        out=integrate(land,plants,record,vcmax,pft_profiles,cohort_pft,cohort_stratum,strata)
        acc=accumulate_carbon_totals(buffer,CohortCarbonTotals(*out.integrated_rates),out.elapsed)
        return (out.state,acc.state,jnp.maximum(water,jnp.abs(out.water_residual)),
            jnp.maximum(energy,jnp.abs(out.energy_residual)),accepted+out.accepted_steps,
            valid&out.valid&jnp.all(acc.valid),win+out.water_input,wloss+out.water_loss,
            ein+out.energy_input,eout+out.energy_output),None
    initial=(land,DailyCarbonState(*(jnp.zeros(2) for _ in range(4))),jnp.asarray(0.),jnp.asarray(0.),jnp.asarray(0,jnp.int32),jnp.asarray(True),*(jnp.asarray(0.) for _ in range(4)))
    (land,buffer,water,energy,accepted,valid,win,wloss,ein,eout),_=jax.lax.scan(jax.checkpoint(step),initial,forcing)
    stage=carbon_day_stage(plants,buffer,prepare(plants).targets,TURNOVER,.25,1.,1,False,
        phase_two=True,prepare_allocation=prepare,growth_allocation=grow)
    audit=DayAudit(stage.budget.gross,stage.budget.net,carbon_total(stage.turnover.litter),stage.pending_carbon,
        stage.carbon_residual,water,energy,accepted,valid&jnp.all(stage.valid),win,wloss,ein,eout)
    return land,stage.state,audit


class ClockedDayAudit(NamedTuple):
    stage: object  # full allocation/litter/pending-carbon receipt; retain downstream
    buffer: DailyCarbonState
    ledger: object
    water_residual: jax.Array  # independent full-day mm
    energy_residual: jax.Array  # independent full-day W/m2
    carbon_residual: jax.Array  # kgC/individual, includes litter and pending
    shortwave_residual: jax.Array  # J/m2, thermal - optical - area exchange
    record_committed: jax.Array
    committed: jax.Array


def advance_clocked_day(land,plants,clock,forcing,next_forcing,doalb,vcmax=50.,*,source_snow,
        pft_profiles=PFT_ROOTS,cohort_pft=PFT_IDS,cohort_stratum=None,strata=1,max_attempts=128,
        validity_policy='strict',grazing=None,phenology=None,deciduous=False,
        hydraulic_dormant=False,is_drought=False,canopy_layer=1,cohort_phenology=None):
    """One 86400-s synthetic source-snow/carbon day, all-or-nothing externally.

    Forcing/next_forcing have matching record axes; doalb supplies each host
    schedule decision. Each accepted record commits land, clock, carbon and
    SW/water/heat receipts together. A failure stops later physical proposals.
    Allocation executes only as a proposal; failed/incomplete days return the
    original land, plants and clock. Audit retains accepted-prefix diagnostics
    and ALL proposed litter/pending receipts. Consume receipts only when
    audit.committed is true; retain them before starting a new day. This is
    fixed-topology staged allocation, not full demography.

    This older synthetic experiment commits every record's next optics
    before allocation. environmental_day.advance_environmental_day defers
    midnight optics until after daily dynamics, following the source host.
    """
    initial=initialize_clocked_carbon_day(land,clock,TEMPLATE)
    def step(day,inputs):
        record,next_record,due=inputs
        def advance(day):
            out=integrate_with_clock(day.land,plants,record,next_record,day.clock,due,vcmax,
                pft_profiles=pft_profiles,cohort_pft=cohort_pft,cohort_stratum=cohort_stratum,strata=strata,
                max_attempts=max_attempts,validity_policy=validity_policy,
                phase_change_model='clapp_hornberger',source_snow=source_snow)
            accepted=accumulate_clocked_record(day,out)
            return accepted.state,accepted.committed
        return jax.lax.cond(day.failed,lambda d:(d,jnp.asarray(False)),advance,day)
    day,commits=jax.lax.scan(jax.checkpoint(step),initial,(forcing,next_forcing,doalb))
    stage=carbon_day_stage(plants,day.carbon,prepare(plants).targets,TURNOVER,.25,1.,canopy_layer,is_drought,
        phase_two=True,prepare_allocation=prepare,growth_allocation=grow,grazing=grazing,phenology=phenology,
        deciduous=deciduous,hydraulic_dormant=hydraulic_dormant,cohort_phenology=cohort_phenology)
    ledger=day.ledger
    water=total_water(day.land.land)-total_water(land.land)+ledger.water_loss-ledger.water_input
    heat=(land_enthalpy(GRID,day.land.land,HYDRAULICS.porosity,THERMAL)
        -land_enthalpy(GRID,land.land,HYDRAULICS.porosity,THERMAL)
        +ledger.energy_output-ledger.energy_input)/86400.
    carbon=(carbon_total(stage.state.carbon)-carbon_total(plants.carbon)
        +carbon_total(stage.total_litter)+stage.pending_carbon-stage.budget.net)
    if stage.herbivory is not None:carbon=carbon+stage.herbivory.consumed
    sw=ledger.thermal_shortwave-ledger.optical_shortwave-ledger.shortwave_area_exchange
    valid=(~day.failed&jnp.all(commits)&(jnp.abs(ledger.elapsed-86400.)<1e-8)
        &jnp.all(stage.valid)&jnp.isfinite(water)&(jnp.abs(water)<1e-7)
        &jnp.isfinite(heat)&(jnp.abs(heat)<1e-4)&jnp.all(jnp.isfinite(carbon)&(jnp.abs(carbon)<1e-10))
        &jnp.isfinite(sw)&(jnp.abs(sw)<1e-6*86400.))
    select=lambda new,old:jnp.where(valid,new,old)
    final_land=jax.tree.map(select,day.land,land)
    final_plants=jax.tree.map(select,stage.state,plants)
    final_clock=jax.tree.map(select,day.clock,clock)
    audit=ClockedDayAudit(stage,day.carbon,ledger,water,heat,carbon,sw,commits,valid)
    return final_land,final_plants,final_clock,audit


def trajectory(vcmax=50.,*,days=2,pft_profiles=PFT_ROOTS,cohort_pft=PFT_IDS,cohort_stratum=None,strata=1):
    forcing=records()
    def day(carry,_):
        land,plants=carry
        land,plants,audit=advance_day(land,plants,forcing,vcmax,pft_profiles,cohort_pft,cohort_stratum,strata)
        return (land,plants),audit
    return jax.lax.scan(jax.checkpoint(day),(LAND,PLANTS),None,length=days)


def main(days=2,gradient=False,two_strata=False):
    ci=jnp.array([1,0]) if two_strata else None
    strata=2 if two_strata else 1
    print('Compiling coupled vegetation/land trajectory...',flush=True)
    (land,plants),audit=jax.jit(lambda vc:trajectory(vc,days=days,cohort_stratum=ci,strata=strata))(50.)
    if not bool(jnp.all(audit.valid)):raise RuntimeError(f'land/carbon day validity: {audit.valid}')
    residual=carbon_total(plants.carbon)-carbon_total(PLANTS.carbon)+jnp.sum(audit.litter+audit.pending-audit.net,axis=0)
    np.testing.assert_allclose(residual,0.,atol=1e-10)
    print('valid land/carbon days:',days,flush=True)
    print('daily GPP (kgC/m2 patch):',np.asarray(jnp.sum(DENSITY*audit.gross,axis=-1)),flush=True)
    print('final diameter / top soil temperature:',np.asarray(plants.diameter),float(land.land.soil.temperature[0]),flush=True)
    print('max carbon / water / energy residual:',float(jnp.max(jnp.abs(residual))),
        float(jnp.max(audit.water_residual)),float(jnp.max(audit.energy_residual)),flush=True)
    water_journal=total_water(land.land)-total_water(LAND.land)+jnp.sum(audit.water_loss-audit.water_input)
    heat_journal=(land_enthalpy(GRID,land.land,HYDRAULICS.porosity,THERMAL)
        -land_enthalpy(GRID,LAND.land,HYDRAULICS.porosity,THERMAL)+jnp.sum(audit.energy_output-audit.energy_input))/(days*86400.)
    np.testing.assert_allclose(water_journal,0.,atol=1e-8)
    np.testing.assert_allclose(heat_journal,0.,atol=1e-4)
    print('whole-trajectory water / energy residual:',float(water_journal),float(heat_journal),flush=True)
    print('accepted land substeps per day:',np.asarray(audit.accepted),flush=True)
    if gradient:
        print('Compiling through-trajectory gradient...',flush=True)
        response=lambda vc:jnp.sum(DENSITY*trajectory(vc,days=days,cohort_stratum=ci,strata=strata)[0][1].carbon.leaf.sum(axis=-1))
        value=jax.jit(jax.grad(response))(50.)
        f=jax.jit(response);eps=.01;numerical=(f(50.+eps)-f(50.-eps))/(2*eps)
        np.testing.assert_allclose(value,numerical,rtol=5e-3,atol=1e-10)
        print('d(final leaf carbon)/d(Vcmax25top), AD / FD:',float(value),float(numerical),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--days',type=int,default=2)
    parser.add_argument('--gradient',action='store_true')
    parser.add_argument('--two-strata',action='store_true',help='place the smaller cohort below the larger cohort')
    args=parser.parse_args()
    if args.days<1:parser.error('--days must be positive')
    main(args.days,args.gradient,args.two_strata)
