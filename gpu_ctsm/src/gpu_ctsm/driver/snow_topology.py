"""Ordered source snow removal/combination/division and explicit receipts."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeophys.snow_topology import (SnowTopologyState,SnowCombination,SnowDivision,
    combine_thin_snow_layers,divide_snow_layers,_energy)
from ..biogeophys.snow_removal import SnowRemoval,remove_snow_layers


class SnowTopologyParameters(NamedTuple):
    minimum_depth: jax.Array  # capacity axis; source dzmin, column mean on soil
    bottom_maximum: jax.Array
    upper_maximum: jax.Array
    minimum_radius: jax.Array
    lake_offset: jax.Array = 0.
    lake: jax.Array = False
    soil_receiver: jax.Array = True


class SnowTopologyUpdate(NamedTuple):
    state: SnowTopologyState
    removal: SnowRemoval
    combination: SnowCombination
    division: SnowDivision
    water_residual: jax.Array
    aerosol_residual: jax.Array
    energy_residual: jax.Array  # remaining + receipts - initial - source internal change
    valid: jax.Array


def update_snow_topology(state,parameters):
    """Apply CombineSnowLayers stages, then DivideSnowLayers in source order.

    Operates on the post-hydrology snow state, without committing soil or
    unresolved-store receipts. Caller must apply those receipts and preserve
    removal.internal_energy_change in the host numerical-energy journal.
    This function does not replace heat transport, phase inversion, compaction
    or snow-cover history. All namelist thresholds are explicit parameters.
    """
    p=parameters
    removed=remove_snow_layers(state,jnp.asarray(p.minimum_depth)[...,0],soil_receiver=p.soil_receiver,
        lake=p.lake,lake_offset=p.lake_offset)
    combined=combine_thin_snow_layers(removed.state,p.minimum_depth,lake_offset=jnp.where(p.lake,p.lake_offset,0.))
    divided=divide_snow_layers(combined.state,p.bottom_maximum,p.upper_maximum,
        minimum_radius=p.minimum_radius,lake_offset=jnp.where(p.lake,p.lake_offset,0.))
    # Inactive slots may be NaN in the caller's padded representation.
    initial=SnowTopologyState(*[jnp.where(state.active,x,0.) for x in state[:5]],
        jnp.where(state.active[...,None],state.aerosol,0.),state.active)
    final=divided.state
    water=jnp.sum(final.liquid+final.ice-initial.liquid-initial.ice,axis=-1)+\
        removed.soil_liquid+removed.soil_ice+removed.unresolved_ice+removed.discarded_water
    aerosol=jnp.sum(final.aerosol-initial.aerosol,axis=-2)+removed.aerosol_removed
    energy=_energy(final)+removed.soil_enthalpy+removed.unresolved_enthalpy+removed.discarded_enthalpy-\
        _energy(initial)-removed.internal_energy_change
    valid=removed.valid&combined.valid&divided.valid&jnp.isfinite(water)&(jnp.abs(water)<1e-8)&\
        jnp.isfinite(energy)&(jnp.abs(energy)<1e-5)&jnp.all(jnp.isfinite(aerosol)&(jnp.abs(aerosol)<1e-12),axis=-1)
    return SnowTopologyUpdate(final,removed,combined,divided,water,aerosol,energy,valid)
