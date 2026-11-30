"""Selected source-phase physical/daily/optical/soil-gas record assembly."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .clocked_carbon_day import ClockedCarbonDay
from .biogeochemical_record import (BiogeochemicalRecordCheckpoint,
    propose_biogeochemical_record, finish_biogeochemical_record)
from .physical_biogeochemical_record import map_physical_biogeochemical_inputs
from .soil_gas_boundary import pre_drainage_reaction_boundary, soil_drainage_boundary
from .soil_biogeochemistry import finish_soil_biogeochemistry
from .soil_methane import SoilMethaneSoilReceipt, propose_soil_reaction
from .source_environment_record import prepare_source_environment_record,commit_source_environment_record,_same_tree
from ..biogeochem.fates_gas_boundary import fates_root_respiration


class SourceRecordCheckpoint(NamedTuple):
    site: object  # EnvironmentalSiteState, with configured litter/holds/NPP
    carbon_phase: object
    biogeochemistry: object  # SoilMethaneCheckpoint
    ledger: object  # DayLedger aligned to the source carbon window


class SourceDynamicsCandidate(NamedTuple):
    site: object
    valid: object
    patch_transfer: object = None  # post- by pre-dynamics patch area fractions


class FatesRootGeometry(NamedTuple):
    cohort_number: object  # individuals, not an unconverted patch density
    site_area: object
    aboveground_fraction: object
    root_fraction: object
    isnew: object
    active: object = True


def demographic_root_geometry(patches, site_area, pft_aboveground, pft_roots):
    """Map configured PFT traits onto the current patch-first inventory."""
    from ..biogeophys.root_profiles import map_pft

    cohorts = patches.cohorts
    active = patches.active[:, None] & cohorts.active & (patches.nocomp_label[:, None] != 0)
    above = map_pft(pft_aboveground, cohorts.pft, active=active)
    roots = map_pft(pft_roots, cohorts.pft, trailing_axes=1, active=active)
    # Invalid active PFT indices must fail the respiration boundary even
    # though map_pft supplies safe zero payloads for gathers.
    aboveground = jnp.where(above.valid & roots.valid, above.values, jnp.nan)
    return FatesRootGeometry(cohorts.number, site_area, aboveground,
                             roots.values, cohorts.isnew, active)


def source_root_respiration(site, geometry):
    """Export respiration using the accepted demographic topology when configured.

    For demographic sites the geometry callback supplies patch-first PFT
    fractions and site area. Counts, new flags and holds come from the same
    inventory. Patch slots run youngest to oldest and cohorts tallest first.
    """
    patches = site.demography
    if patches is None:
        return fates_root_respiration(site.respiration_hold, *geometry[:-1],
                                      active=geometry.active)
    cohorts = patches.cohorts
    shape = cohorts.number.shape
    if (len(shape) != 2 or jnp.shape(geometry.aboveground_fraction) != shape
            or jnp.ndim(geometry.root_fraction) != 3
            or geometry.root_fraction.shape[:2] != shape):
        raise ValueError('demographic respiration requires patch-first cohort fractions')
    def ordered(x):
        return x[::-1].reshape((shape[0] * shape[1],) + x.shape[2:])

    active = patches.active[:, None] & cohorts.active & (patches.nocomp_label[:, None] != 0)
    return fates_root_respiration(
        jax.tree.map(ordered, cohorts.memory.respiration),
        ordered(cohorts.number), geometry.site_area,
        ordered(geometry.aboveground_fraction), ordered(geometry.root_fraction),
        ordered(cohorts.isnew), active=ordered(active))


class SourceRecordStep(NamedTuple):
    checkpoint: SourceRecordCheckpoint
    record: object
    environment: object
    biogeochemistry: object  # uncommitted proposals/journals unless committed
    window_ledger: object  # includes this record, before any daily reset
    committed: object
    dynamics_valid: object = None


def advance_source_record(initial,current_time_of_day,physics,dynamics,finish_optics,build_inputs,
        root_geometry,physical_grid,hydraulics,*,supplemental_nitrogen,transport_spinup_multiplier=1.,demographic_root_traits=None, early_soil=False):
    """Pure callbacks with one final selection; fixed pointwise capacities.

    physics(site) -> completed uncommitted interval, no record summary update.
    dynamics(site, prepared) -> SourceDynamicsCandidate; called only on gate.
    finish_optics(old_site, interval, daily_site) -> actual clocked record.
    build_inputs(old_site, daily_site, prepared, interval) -> BGC parameters and
    held old litter/mineral fields. Actual snapshots replace physical fields.
    With early_soil, build_inputs must supply identical soil parameters and
    reaction/transport inputs for the old and daily sites. Only gas patch
    fields may depend on the daily site.
    root_geometry(daily_site) -> explicit source cohort/site/root mapping.

    Callbacks must be real producers for a simulation, not validity stubs.
    This assembler does not initialize a site, invent missing N/litter inputs,
    certify callback journals, or implement unported demographic processes.
    """
    site=initial.site
    if (site.respiration_hold is None and site.demography is None) or site.patch_npp is None:
        raise ValueError('source runner requires checkpointed FATES respiration and patch NPP')
    interval=physics(site)
    carbon_active = True
    if site.demography is not None:
        patches = site.demography
        carbon_active = patches.active[:, None] & patches.cohorts.active
        shape = initial.carbon_phase.buffer.gross.shape
        if shape == carbon_active.shape[1:] and carbon_active.shape[0] == 1:
            carbon_active = carbon_active[0]
        elif shape != carbon_active.shape:
            raise ValueError('carbon buffer must match demographic cohort slots')
    prepared=prepare_source_environment_record(site,initial.carbon_phase,interval,
        current_time_of_day,active=carbon_active)
    if demographic_root_traits is not None and (site.demography is None or site.patch_roots is None):
        raise ValueError('initialize demographic patches and held patch root exports')
    def with_conductance(accepted_site):
        patches = accepted_site.demography
        if patches is None:
            return accepted_site
        cohorts = patches.cohorts
        conductance = prepared.interval.state.auxiliary.conductance
        shape = cohorts.number.shape
        if conductance.shape == shape[1:] and shape[0] == 1:
            conductance = conductance[None, :]
        elif conductance.shape != shape:
            raise ValueError('accepted conductance must match cohort slots')
        active = patches.active[:, None] & cohorts.active
        memory = cohorts.memory._replace(conductance=jnp.where(active, conductance, 0.))
        patches = patches._replace(cohorts=cohorts._replace(memory=memory))
        if prepared.patch_histories is not None:
            patches = patches._replace(extra={**patches.extra, 'histories': prepared.patch_histories})
        return accepted_site._replace(demography=patches)

    plant_water = getattr(prepared.interval.integrated_rates, 'plant_water', None)
    transfer = None
    if plant_water is not None and plant_water.patches is not None:
        transfer = jnp.eye(site.demography.active.size, dtype=plant_water.transpiration.dtype)

    def day(_):
        candidate = dynamics(with_conductance(site), prepared)
        if candidate.site.demography is not None:
            from ..biogeochem.fates_npp_boundary import demographic_patch_npp

            geometry = root_geometry(candidate.site)
            npp = demographic_patch_npp(candidate.site.demography,
                                        geometry.aboveground_fraction)
            candidate = candidate._replace(site=candidate.site._replace(patch_npp=npp),
                                            valid=candidate.valid & npp.valid)
        if demographic_root_traits is not None:
            from ..biogeochem.fates_patch_boundary import demographic_patch_roots

            roots = demographic_patch_roots(candidate.site.demography, *demographic_root_traits)
            candidate = candidate._replace(site=candidate.site._replace(patch_roots=roots),
                                            valid=candidate.valid & roots.valid)
        if transfer is not None and candidate.patch_transfer is None:
            candidate = candidate._replace(patch_transfer=transfer)
        return candidate
    def hold(_):
        return SourceDynamicsCandidate(with_conductance(site)._replace(land=prepared.interval.state),
                                       jnp.asarray(True), transfer)
    soil_receipt = None
    if early_soil:
        early = build_inputs(site, site, prepared, prepared.interval)
        forcing = early.reaction_forcing
        if site.soil_litter_flux is not None:
            if jnp.shape(site.soil_litter_flux) != jnp.shape(forcing.carbon_litter):
                raise ValueError('held old litter must match explicit decomposition mapping')
            forcing = forcing._replace(carbon_litter=site.soil_litter_flux)
        physical = prepared.interval.endpoint
        forcing, organic_grid, suction, _ = pre_drainage_reaction_boundary(
            physical.water.pre_drainage, physical_grid, hydraulics, forcing,
            early.gas_forcing.soil.temperature.size)
        forcing, reaction, potential_valid = propose_soil_reaction(
            initial.biogeochemistry, forcing, early.soil_parameters,
            organic_grid, early.mixing_parameters, early.active_layer,
            early.previous_active_layer, early.bedrock_index, prepared.interval.elapsed,
            suction, supplemental_nitrogen=supplemental_nitrogen,
            transport_spinup_multiplier=transport_spinup_multiplier)
        soil = finish_soil_biogeochemistry(
            initial.biogeochemistry.soil, forcing, organic_grid,
            prepared.interval.elapsed, soil_drainage_boundary(physical.water, physical_grid),
            early.soluble_nitrate_fraction, reaction)
        soil_receipt = SoilMethaneSoilReceipt(forcing, potential_valid, soil)
    daily=jax.lax.cond(prepared.carbon.due,day,hold,operand=None)
    interval=prepared.interval
    if transfer is not None:
        integrated = interval.integrated_rates
        water = integrated.plant_water
        water = water._replace(patches=jax.tree.map(lambda x: daily.patch_transfer @ x, water.patches))
        interval = interval._replace(integrated_rates=integrated._replace(plant_water=water))
    inputs=build_inputs(site,daily.site,prepared,interval)
    # Soil sees OLD litter even when FATES just published a new export. The
    # methane root/NPP fields below instead see the post-dynamics candidate.
    if site.soil_litter_flux is not None:
        # Both held exports and the CENTURY litter adapter use
        # chemical class first and decomposition layer last.
        litter=site.soil_litter_flux
        if jnp.shape(litter)!=jnp.shape(inputs.reaction_forcing.carbon_litter):
            raise ValueError('held old litter must match explicit decomposition mapping')
        inputs=inputs._replace(reaction_forcing=inputs.reaction_forcing._replace(carbon_litter=litter))
    geometry=root_geometry(daily.site)
    root=source_root_respiration(daily.site,geometry)
    inputs=inputs._replace(root_respiration_boundary=root,patch_npp_boundary=daily.site.patch_npp)
    if daily.site.patch_roots is not None:
        inputs=inputs._replace(patch_root_boundary=daily.site.patch_roots)
    old_day=ClockedCarbonDay(site.land,site.clock,initial.carbon_phase.buffer,initial.ledger,jnp.asarray(False))
    physical=interval.endpoint
    if physical is None:raise ValueError('source runner requires the actual completed physical endpoint')
    mapped, coherent_physics = map_physical_biogeochemical_inputs(
        interval, inputs, physical.water, physical_grid, hydraulics,
        physical_timestep=initial.carbon_phase.timestep,
        ground_temperature=physical.state.soil.temperature[0])
    proposal = propose_biogeochemical_record(
        initial.biogeochemistry, interval, mapped,
        supplemental_nitrogen=supplemental_nitrogen,
        transport_spinup_multiplier=transport_spinup_multiplier, soil_receipt=soil_receipt)
    packet = finish_optics(site, interval, daily.site)
    checked = packet._replace(committed=packet.committed & coherent_physics)
    bio = finish_biogeochemical_record(
        BiogeochemicalRecordCheckpoint(old_day, initial.biogeochemistry),
        checked, mapped, proposal, carbon_active=carbon_active)
    land = bio.checkpoint.day.land
    if getattr(land.auxiliary, 'canopy_water', None) is not None:
        land = land._replace(auxiliary=daily.site.land.auxiliary)
    candidate=daily.site._replace(land=land,clock=bio.checkpoint.day.clock)
    coherent=_same_tree(bio.checkpoint.day.carbon,prepared.carbon.daily)
    environment=commit_source_environment_record(site,initial.carbon_phase,prepared,candidate,
        bio.committed&packet.committed&daily.valid&coherent,dynamics_valid=daily.valid)
    valid=environment.committed
    ledger=jax.tree.map(lambda x:jnp.where(prepared.carbon.due,jnp.zeros_like(x),x),bio.checkpoint.day.ledger)
    proposed=SourceRecordCheckpoint(environment.site,environment.carbon_phase,bio.checkpoint.biogeochemistry,ledger)
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),proposed,initial)
    return SourceRecordStep(selected,packet,prepared,bio.biogeochemistry,bio.checkpoint.day.ledger,valid,
                            daily.valid)
