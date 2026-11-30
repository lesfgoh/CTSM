"""Accepted single physical step -> authoritative soil/gas record inputs."""
import jax
import jax.numpy as jnp
from .soil_gas_boundary import soil_gas_physical_boundary
from .water_storage_boundary import physical_water_storage
from .biogeochemical_record import accept_biogeochemical_record


def accept_physical_biogeochemical_record(initial,record,inputs,water,physical_grid,hydraulics,*,
        physical_timestep,ground_temperature,supplemental_nitrogen,transport_spinup_multiplier=1.,carbon_active=True):
    """Selected one-column source record with a complete drainage boundary.

    Plant/excess-ice/aquifer baseline fields remain explicit held inputs.
    Physical water/temperature/snow fields cannot be supplied independently.
    Multi-substep records require a valid deferred-drainage source receipt;
    a last adaptive endpoint alone is insufficient.
    Record clock/optics/carbon receipts must come from their actual producers.
    """
    mapped, coherent = map_physical_biogeochemical_inputs(
        record.interval, inputs, water, physical_grid, hydraulics,
        physical_timestep=physical_timestep, ground_temperature=ground_temperature)
    packet=record._replace(committed=record.committed&coherent)
    return accept_biogeochemical_record(initial,packet,mapped,supplemental_nitrogen=supplemental_nitrogen,
        transport_spinup_multiplier=transport_spinup_multiplier,carbon_active=carbon_active)


def map_physical_biogeochemical_inputs(interval, inputs, water, physical_grid,
        hydraulics, *, physical_timestep, ground_temperature):
    """Map current physical receipts without depending on next-record optics."""
    if inputs.water_stores.soil_liquid.shape[0]!=1:
        raise ValueError('single complete column required; vmap independent sites')
    b=soil_gas_physical_boundary(water,physical_grid,hydraulics,inputs.reaction_forcing,
        inputs.gas_forcing,ground_temperature=ground_temperature)
    endpoint=jax.tree.map(lambda x:jnp.asarray(x)[None,...],water.state)
    held=inputs.water_stores
    unresolved=False if water.unresolved_snow_mask is None else water.unresolved_snow_mask
    stores=physical_water_storage(endpoint,plant_water=held.plant_water,excess_ice=held.excess_ice,
        aquifer_baseline=held.aquifer_baseline,hydrologically_active=held.hydrologically_active,
        unresolved_snow=jnp.atleast_1d(unresolved))
    scheduling=interval.accepted_steps==1
    if water.source_record is not None:
        receipt=water.source_record
        scheduling=(receipt.valid&(receipt.accepted_steps==interval.accepted_steps)
            &(jnp.abs(receipt.duration-interval.elapsed)<1e-10))
    coherent=(b.valid&jnp.all(stores.valid)&(jnp.asarray(inputs.gas_column)==0)
        &scheduling&jnp.isfinite(physical_timestep)
        &(jnp.abs(interval.elapsed-physical_timestep)<1e-10))
    gas_forcing=b.gas_forcing
    transport=getattr(interval.integrated_rates,'plant_water',None)
    if transport is not None:
        ng=gas_forcing.soil.temperature.size
        weight = gas_forcing.patches.weight
        if transport.root_extraction.shape != (ng,):
            raise ValueError('plant-water record must match gas layers')
        if transport.patches is None:
            if weight.shape != (1,):
                raise ValueError('patch-resolved gas forcing requires patch plant-water integrals')
            amount = jnp.atleast_1d(transport.transpiration)
            roots = transport.root_extraction[None, :]
        else:
            amount, roots = transport.patches
            if amount.shape != weight.shape or roots.shape != weight.shape + (ng,):
                raise ValueError('plant-water integrals must match gas patch and layer capacity')
        effective = roots / jnp.where(amount > 0., amount, 1.)[:, None]
        coherent &= jnp.abs(weight.sum() - 1.) < 1e-12
        coherent &= jnp.all(jnp.isfinite(amount) & (amount >= 0.))
        coherent &= jnp.all(jnp.isfinite(roots) & (roots >= 0.))
        coherent &= jnp.all(jnp.abs(roots.sum(axis=-1) - amount) < 1e-8)
        coherent &= jnp.abs(weight @ amount - transport.transpiration) < 1e-8
        coherent &= jnp.all(jnp.abs(weight @ roots - transport.root_extraction) < 1e-8)
        gas_forcing=gas_forcing._replace(patches=gas_forcing.patches._replace(
            transpiration=amount/jnp.where(physical_timestep>0.,physical_timestep,1.),
            effective_roots=effective))
    if water.non_aquifer is not None:
        # WaterStateType cold initialization fixes wa to its reference when
        # use_aquifer_layer is false; it remains a baseline-cancelled store.
        coherent=coherent&jnp.all(jnp.abs(stores.stores.aquifer-held.aquifer_baseline)<1e-12)
    mapped=inputs._replace(reaction_forcing=b.reaction_forcing,gas_forcing=gas_forcing,
        grid=b.organic_grid,drainage=b.drainage,water_stores=stores.stores,
        snow_depth=b.snow_depth,runoff=b.surface_runoff)
    return mapped, coherent
