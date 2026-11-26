"""Bottom-up source excess-water routing with conservative donor enthalpy."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SaturationRedistribution(NamedTuple):
    liquid: jax.Array  # retained kg/m2 per layer
    enthalpy: jax.Array  # retained J/m2; liquid at freezing is the zero reference
    upward_water: jax.Array  # kg/m2 across each layer's top face
    upward_enthalpy: jax.Array  # J/m2 across each layer's top face
    surface_water: jax.Array
    surface_enthalpy: jax.Array
    water_residual: jax.Array
    energy_residual: jax.Array
    valid: jax.Array


def redistribute_saturation(liquid, ice, enthalpy, capacity, dry_heat_capacity):
    """Move excess liquid upward, then export top-layer excess to the surface.

    The layer water rule is SoilWaterMovementMod's bottom-up over_saturation
    loop, extended through the top layer to a separate surface store. capacity
    is effective liquid pore capacity (kg/m2), excluding ice volume. No pond
    storage is hidden inside the top soil layer. Input liquid may exceed
    capacity, but negative liquid or ice exceeding pore volume is invalid.

    For heat, each layer mixes incoming water with its current bulk enthalpy
    before exporting excess at the mixed temperature. Ice mass stays fixed
    during routing; the caller subsequently solves heat/phase equilibrium.
    This conservative heat extension is not present in the source water loop.
    All transfers are explicit outputs; no water or enthalpy is discarded.
    """
    liquid, ice, energy, capacity, dry = jnp.broadcast_arrays(
        liquid, ice, enthalpy, capacity, dry_heat_capacity)
    initial_liquid, initial_energy = liquid, energy
    carry = (jnp.zeros_like(liquid[..., 0]), jnp.zeros_like(energy[..., 0]))
    def layer(carry, values):
        incoming, incoming_energy = carry
        water, frozen, heat, cap, solid = values
        water = water+incoming
        heat = heat+incoming_energy
        heat_capacity = solid+4188.*water+2117.27*frozen
        temperature_offset = (heat+333700.*frozen)/heat_capacity
        excess = jnp.maximum(water-cap, 0.)
        outgoing_energy = 4188.*excess*temperature_offset
        return (excess, outgoing_energy), (water-excess, heat-outgoing_energy, excess, outgoing_energy)
    values = tuple(jnp.moveaxis(x, -1, 0) for x in (liquid, ice, energy, capacity, dry))
    (surface, surface_energy), outputs = jax.lax.scan(layer, carry, values, reverse=True)
    liquid, energy, upward, upward_energy = (jnp.moveaxis(x, 0, -1) for x in outputs)
    water_residual = jnp.sum(liquid-initial_liquid, axis=-1)+surface
    energy_residual = jnp.sum(energy-initial_energy, axis=-1)+surface_energy
    valid = (jnp.all(jnp.isfinite(initial_liquid)&(initial_liquid>=0.)
        &jnp.isfinite(ice)&(ice>=0.)&jnp.isfinite(initial_energy)
        &jnp.isfinite(capacity)&(capacity>=0.)&jnp.isfinite(dry)&(dry>0.)
        &jnp.isfinite(liquid)&(liquid>=0.)&(liquid<=capacity+1e-10)
        &jnp.isfinite(energy), axis=-1)
        &jnp.isfinite(water_residual)&(jnp.abs(water_residual)<1e-9)
        &jnp.isfinite(energy_residual)&(jnp.abs(energy_residual)<1e-6))
    return SaturationRedistribution(liquid, energy, upward, upward_energy,
        surface, surface_energy, water_residual, energy_residual, valid)
