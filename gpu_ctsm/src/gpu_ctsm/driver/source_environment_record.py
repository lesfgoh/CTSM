"""Source-phase record carbon/temperature preparation and atomic selection."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.carbon import CohortCarbonTotals
from ..biogeochem.running_summary import update_fixed_window
from .source_carbon_phase import prepare_source_carbon_record,commit_source_carbon_record
from .phenology import environmental_exports_valid,prepare_site_phenology_day
from ..biogeophys.soil_water import matric_suction
from ..biogeophys.soil_domain import hydrologic_grid, hydrologic_parameters, take_hydrologic


def _same_tree(a,b):
    if jax.tree.structure(a)!=jax.tree.structure(b):raise ValueError('preserve source environmental checkpoint structure')
    pairs=zip(jax.tree.leaves(a),jax.tree.leaves(b))
    return jnp.all(jnp.stack([jnp.array_equal(x,y,equal_nan=True) for x,y in pairs])) if jax.tree.leaves(a) else jnp.array(True)


class SourceEnvironmentProposal(NamedTuple):
    interval: object  # updated mean, no optics/clock/dynamics commit
    carbon: object  # SourceCarbonRecord, includes current accepted leaf flux
    daily_temperature: object  # latest completed source tveg24, not current partial mean
    valid: object
    patch_histories: object = None


def prepare_source_environment_record(initial,carbon_phase,interval,current_time_of_day,*,active=True):
    """WrapUpdateFatesRmean once, then expose source daily carbon and tveg24.

    interval comes from uncommitted physical integration; its summary must
    still equal the start-of-record checkpoint. Physical adaptive trials must
    not have already updated the source record summary. On a daily gate the
    caller uses carbon.daily, carbon.window_seconds and daily_temperature to
    prepare actual site/cohort dynamics before methane and next optics.
    """
    memory=interval.state.auxiliary;old=initial.land.auxiliary
    if memory.temperature_summary is None or old.temperature_summary is None or memory.temperature is None:
        raise ValueError('initialize source canopy temperature and summary')
    unchanged=_same_tree(memory.temperature_summary,old.temperature_summary)
    temperature = memory.temperature
    patches = initial.demography
    if jnp.ndim(temperature) == 1 and jnp.ndim(memory.temperature_summary.mean) == 0:
        if patches is None or temperature.shape != patches.active.shape:
            raise ValueError('one temperature per patch required for the site summary')
        weights = jnp.where(patches.active, patches.area, 0.)
        temperature = jnp.sum(weights * jnp.where(patches.active, temperature, 0.)) / jnp.sum(weights)
    summary=update_fixed_window(memory.temperature_summary,temperature)
    values=interval.integrated_rates
    values=values.carbon if hasattr(values,'carbon') else values
    carbon=prepare_source_carbon_record(carbon_phase,CohortCarbonTotals(*values),interval.elapsed,current_time_of_day,active=active)
    temperature_valid = jnp.all(summary.valid & jnp.isfinite(memory.temperature)
        & (memory.temperature > 0.) & (summary.state.definition.period == 86400.)
        & (summary.state.definition.update_period == carbon_phase.timestep))
    valid=(interval.valid&interval.completed&carbon.valid&temperature_valid&unchanged
        &(initial.clock.step==carbon_phase.records)
        &(jnp.abs(interval.elapsed-carbon_phase.timestep)<1e-10))
    state=interval.state._replace(auxiliary=memory._replace(temperature_summary=summary.state))
    patch_histories = None
    temperature = summary.state.mean
    if patches is not None and isinstance(patches.extra, dict) and 'histories' in patches.extra:
        from ..demography.patch_history import update_patch_temperature_histories

        histories = update_patch_temperature_histories(
            patches.extra['histories'], jnp.atleast_1d(memory.temperature),
            active=patches.active & (patches.nocomp_label != 0),
            water_stress=None if memory.pft_water_stress is None else jnp.atleast_2d(memory.pft_water_stress))
        patch_histories = histories.state
        temperature = patch_histories.temperature.mean
        valid = valid & histories.valid
    return SourceEnvironmentProposal(interval._replace(state=state,valid=valid),
                                     carbon, temperature, valid, patch_histories)


def prepare_source_site_phenology(initial,proposal,latitude,day_of_year,parameters,patch_canopy_area,
        grid,hydraulics,root_fraction,max_rooting_index,*,hydrologic_layers=None):
    """Actual site-memory/environment proposal from source completed tveg24.

    Call on the source daily gate after the physical/summary record. Soil is
    post-drainage, as at FATES dynamics in clm_driver. The running mean's
    partial current_mean and instantaneous canopy temperature are not used.
    """
    soil=proposal.interval.state.land.soil
    if hydrologic_layers is not None:
        root_fraction = take_hydrologic(root_fraction, grid, hydrologic_layers)
        hydraulics = hydrologic_parameters(hydraulics, grid, hydrologic_layers)
        grid = hydrologic_grid(grid, hydrologic_layers)
        soil = jax.tree.map(lambda x: x[..., :hydrologic_layers], soil)
    temperatures=jnp.atleast_1d(proposal.daily_temperature)
    if temperatures.shape!=jnp.shape(patch_canopy_area):
        raise ValueError('explicit temperature for every phenology patch required')
    day=prepare_site_phenology_day(initial.phenology,latitude,day_of_year,parameters,
        temperatures,patch_canopy_area,
        soil.liquid/(1000.*grid.thickness),soil.temperature,
        matric_suction(soil.liquid,grid,hydraulics),root_fraction,max_rooting_index)
    return day._replace(valid=day.valid&proposal.valid&proposal.carbon.due)


class SourceEnvironmentCommit(NamedTuple):
    site: object
    carbon_phase: object
    committed: object


def commit_source_environment_record(initial,initial_phase,proposal,candidate,record_valid,*,dynamics_valid=True):
    """Select physical/optical/site/plant/exports and phase under one flag.

    record_valid must include the actual BGC and optical proposals. Their
    histories must be selected with this same flag in the outer checkpoint.
    This function does not construct or certify a missing physics/BGC model.
    Daily fields hold on non-gate records; source time/date/clock counters and
    temperature summary cannot be skipped, duplicated or reset at recycling.
    """
    if any(jnp.ndim(x)!=0 for x in (record_valid,proposal.valid,candidate.clock.step,initial.clock.step)):
        raise ValueError('source environment record is pointwise; use vmap for sites')
    due=proposal.carbon.due
    valid=(proposal.valid&jnp.asarray(record_valid,bool)&jnp.where(due,dynamics_valid,True)
        &(candidate.clock.step==initial.clock.step+1)
        &(candidate.phenology.model_date==initial.phenology.model_date+due.astype(jnp.int32))
        &_same_tree(candidate.land.land,proposal.interval.state.land)
        &_same_tree(candidate.land.auxiliary.temperature_summary,proposal.interval.state.auxiliary.temperature_summary)
        &environmental_exports_valid(initial,candidate.litter,candidate.soil_litter_flux,
            candidate.respiration_hold,candidate.patch_npp,candidate.patch_roots))
    if initial.demography is not None:
        from ..demography.patch_fusion import patch_state_valid

        patches = candidate.demography
        prior = initial.demography
        if (jax.tree.structure(patches) != jax.tree.structure(prior)
                or any(a.shape != b.shape or a.dtype != b.dtype
                       for a, b in zip(jax.tree.leaves(patches), jax.tree.leaves(prior)))):
            raise ValueError('preserve demographic checkpoint capacities and dtypes')
        if patches.active.ndim != 1:
            raise ValueError('demographic checkpoint requires a leading patch axis')
        pft_capacity = patches.litter.seeds.viable.shape[-1]

        def validate_patch(patch):
            return jax.lax.cond(patch.active, lambda p: patch_state_valid(p, pft_capacity),
                                lambda p: jnp.array(True), patch)

        def validate_inventory(_):
            active = patches.active
            slots = jnp.arange(active.size)
            same_id = patches.identifier[:, None] == patches.identifier[None, :]
            duplicate = jnp.any(same_id & active[:, None] & active[None, :]
                                & (slots[:, None] != slots[None, :]))
            return jnp.any(active) & ~duplicate & jnp.all(jax.lax.map(validate_patch, patches))

        def validate_held(_):
            cohorts = patches.cohorts
            conductance = proposal.interval.state.auxiliary.conductance
            if conductance.ndim == 1 and patches.active.size == 1:
                conductance = conductance[None, :]
            active = patches.active[:, None] & cohorts.active
            if conductance.shape != cohorts.number.shape:
                raise ValueError('accepted conductance must match cohort slots')
            expected = jnp.where(active, conductance, 0.)
            without_conductance = patches._replace(cohorts=cohorts._replace(
                memory=cohorts.memory._replace(conductance=prior.cohorts.memory.conductance)))
            expected_patch = prior
            if proposal.patch_histories is not None:
                expected_patch = prior._replace(extra={**prior.extra, 'histories': proposal.patch_histories})
            return (_same_tree(without_conductance, expected_patch)
                    & jnp.array_equal(cohorts.memory.conductance, expected)
                    & jnp.all(jnp.isfinite(expected) & (expected >= 0.)))

        valid = valid & jax.lax.cond(due, validate_inventory, validate_held, operand=None)
        local_water = getattr(candidate.land.auxiliary, 'canopy_water', None)
        if local_water is not None:
            area = jnp.where(patches.active, patches.area, 0.)
            area = area / jnp.sum(area)
            for local, column in zip(local_water, candidate.land.land.canopy):
                stored = jnp.where(patches.active, local, 0.)
                valid &= (jnp.all(jnp.isfinite(stored) & (stored >= 0.))
                          & (jnp.abs(area @ stored - column) < 1e-9))
    elif candidate.demography is not None:
        raise ValueError('allocate demographic checkpoint before compiled records')
    if (initial.patch_topology is None) != (candidate.patch_topology is None):
        raise ValueError('allocate patch topology before compiled records')
    if candidate.patch_topology is not None:
        from ..demography.patch_area import patch_numbers

        topology = candidate.patch_topology
        previous = initial.patch_topology
        if candidate.demography is None:
            raise ValueError('patch topology requires demographic inventory')
        if (jax.tree.structure(topology) != jax.tree.structure(previous)
                or any(a.shape != b.shape or a.dtype != b.dtype
                       for a, b in zip(jax.tree.leaves(topology), jax.tree.leaves(previous)))):
            raise ValueError('preserve patch topology capacities and dtypes')
        valid = valid & jnp.where(due,
            (topology.next_identifier >= previous.next_identifier)
            & jnp.array_equal(topology.patch_numbers, patch_numbers(candidate.demography))
            & jnp.isfinite(topology.resize_error),
            _same_tree(topology, previous))
        if topology.spread is not None:
            valid = valid & jnp.isfinite(topology.spread) & (topology.spread >= 0.) & (topology.spread <= 1.)
    held=('plants','phenology','litter','soil_litter_flux','respiration_hold','patch_npp','patch_roots')
    for name in held:valid=valid&(due|_same_tree(getattr(candidate,name),getattr(initial,name)))
    phase=commit_source_carbon_record(initial_phase,proposal.carbon,valid)
    valid=valid&phase.committed
    site=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,initial)
    return SourceEnvironmentCommit(site,phase.state,valid)
