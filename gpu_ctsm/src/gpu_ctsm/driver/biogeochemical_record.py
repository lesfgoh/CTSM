"""One accepted physical/carbon/clock + soil/gas checkpoint selection."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.evolving_land import EvolvingLandState
from ..state.hydrology import SnowLayers
from .clocked_carbon_day import accumulate_clocked_record
from .soil_methane import soil_methane_step


class BiogeochemicalRecordCheckpoint(NamedTuple):
    day: object  # ClockedCarbonDay, includes physical/optical/vegetation memory and daily buffers
    biogeochemistry: object  # SoilMethaneCheckpoint


class SoilMethaneRecordInputs(NamedTuple):
    reaction_forcing: object  # actual PRE-drainage snapshot plus held plant C/N boundary
    soil_parameters: object
    grid: object
    mixing_parameters: object
    active_layer: object
    previous_active_layer: object
    bedrock_index: object
    drainage: object  # actual POST-drainage water/fluxes
    soluble_nitrate_fraction: object
    gas_forcing: object  # actual POST-drainage physical inputs, held FATES root/year boundaries
    gas_parameters: object
    water_stores: object  # complete source endwb stores, column/ground axes
    column_weights: object
    river_volume: object
    grid_area_km2: object
    gas_column: object
    saturation_threshold: object
    tws_slope: object
    tws_intercept: object
    snow_depth: object
    runoff: object
    latitude: object
    runoff_timescale: object
    high_latitude_factor: object
    surface_redox_timescale: object
    root_respiration_boundary: object = None  # source FATES held-root export, with validity receipt
    patch_npp_boundary: object = None  # source instantaneous PARTEH patch NPP, with validity
    patch_root_boundary: object = None  # source held anatomical patch root/woody export
    nongrass_porosity_ratio: object = None  # explicit native methane parameter


class BiogeochemicalRecordStep(NamedTuple):
    checkpoint: BiogeochemicalRecordCheckpoint
    biogeochemistry: object  # proposals/receipts, usable only on final commit
    committed: jax.Array


def accept_biogeochemical_record(initial,physical_record,inputs,*,supplemental_nitrogen,transport_spinup_multiplier=1.,carbon_active=True):
    """Consume one source-length accepted record, never adaptive attempts.

    Physical packet must carry EvolvingLandState and valid carbon/snow/SW
    journals. Its endpoint is checked against supplied gas/storage fields.
    Reaction inputs remain an explicit pre-drainage snapshot; they cannot be
    reconstructed from this endpoint. Midnight plant/phenology/litter changes
    must still wrap the same complete daily checkpoint in the outer driver.
    A failed soil/gas record restores all stores, clock and buffers and sets
    the existing sticky day failure flag, preventing skips/duplicates.
    """
    bio = propose_biogeochemical_record(
        initial.biogeochemistry, physical_record.interval, inputs,
        supplemental_nitrogen=supplemental_nitrogen,
        transport_spinup_multiplier=transport_spinup_multiplier)
    return finish_biogeochemical_record(initial, physical_record, inputs, bio,
                                        carbon_active=carbon_active)


def propose_biogeochemical_record(initial, interval, inputs, *,
        supplemental_nitrogen, transport_spinup_multiplier=1., soil_receipt=None):
    """Propose soil and methane updates from current-record inputs."""
    return soil_methane_step(initial, timestep=interval.elapsed,
        supplemental_nitrogen=supplemental_nitrogen,
        transport_spinup_multiplier=transport_spinup_multiplier,
        soil_receipt=soil_receipt, **inputs._asdict())


def finish_biogeochemical_record(initial, physical_record, inputs, bio, *, carbon_active=True):
    """Select the proposal only after the physical and optical receipts pass."""
    if not isinstance(physical_record.interval.state,EvolvingLandState):
        raise ValueError('accepted physical packet must carry EvolvingLandState')
    physical=accumulate_clocked_record(initial.day,physical_record,active=carbon_active)
    endpoint=physical_record.interval.state.land;f=inputs.gas_forcing;stores=inputs.water_stores
    index=jnp.clip(jnp.asarray(inputs.gas_column),0,stores.soil_liquid.shape[0]-1).astype(jnp.int32)
    ng=f.soil.temperature.size
    if endpoint.soil.liquid.shape!=stores.soil_liquid[index].shape:
        raise ValueError('complete physical ground stores must match source endwb mapping')
    geometry=(jnp.all(jnp.abs(endpoint.soil.liquid-stores.soil_liquid[index])<1e-12)
        &jnp.all(jnp.abs(endpoint.soil.ice-stores.soil_ice[index])<1e-12)
        &jnp.all(jnp.abs(endpoint.soil.temperature[:ng]-f.soil.temperature)<1e-12)
        &(jnp.abs(endpoint.canopy.liquid-stores.canopy_liquid[index])<1e-12)
        &(jnp.abs(endpoint.canopy.snow-stores.canopy_snow[index])<1e-12)
        &(jnp.abs(endpoint.surface.water-stores.surface_water[index])<1e-12)
        &(jnp.abs(endpoint.aquifer.water-stores.aquifer[index])<1e-12))
    source_snow=jnp.sum(jnp.where(stores.snow_active[index],stores.snow_liquid[index]+stores.snow_ice[index],0.))+stores.unresolved_snow[index]
    physical_snow=jnp.sum(endpoint.snow.water) if isinstance(endpoint.snow,SnowLayers) else endpoint.snow.water
    geometry=geometry&(jnp.abs(source_snow-physical_snow)<1e-12)
    valid=physical.committed&bio.committed&geometry
    candidate=BiogeochemicalRecordCheckpoint(physical.state,bio.checkpoint)
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,initial)
    selected=selected._replace(day=selected.day._replace(failed=initial.day.failed|~valid))
    return BiogeochemicalRecordStep(selected,bio,valid)
