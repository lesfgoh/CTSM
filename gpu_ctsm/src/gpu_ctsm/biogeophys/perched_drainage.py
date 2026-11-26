"""Non-hillslope SoilHydrologyMod.PerchedLateralFlow, with heat accounting."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .soil_hydraulics import hydraulics_valid
from ..state.soil import SoilState


class PerchedDrainageParameters(NamedTuple):
    slope_degrees: jax.Array
    baseflow_scalar: jax.Array
    minimum_specific_yield: jax.Array


class PerchedDrainage(NamedTuple):
    state: SoilState
    drainage: jax.Array  # actual mm/s leaving the column
    requested: jax.Array  # source potential drainage, mm/s
    layer_removal: jax.Array  # kg/m2 over the timestep
    enthalpy_flux: jax.Array  # W/m2; liquid sensible heat relative to 273.15 K
    water_residual: jax.Array
    energy_residual: jax.Array
    valid: jax.Array


def perched_drainage(grid, state, hydraulics, frost_depth, perched_depth,
                     slope_degrees, baseflow_scalar, minimum_specific_yield, timestep):
    """Drain the unfrozen region above a supplied frost table.

    Ports the non-hillslope source branch, including layer-mean conductivity,
    CH yield, top-to-bottom removal, and unmet drainage returned to the budget.
    Depths must come from the same hydrologic domain as state. The source
    assumes each yield-based removal is funded by liquid storage: an unfunded
    proposal is invalid here, rather than silently clipped. Frozen soil/ice
    is not drained. Temperature is unchanged by outgoing liquid at local T.

    Discrete layer selection and min/max branches are piecewise differentiable.
    No hillslope inflow, water-table recomputation or aquifer exchange occurs.
    """
    t, liquid, ice, poro, hk, suction, exponent = jnp.broadcast_arrays(
        state.temperature, state.liquid, state.ice, *hydraulics)
    frost, perched, slope, scalar, minimum, dt, _ = jnp.broadcast_arrays(
        frost_depth, perched_depth, slope_degrees, baseflow_scalar,
        minimum_specific_yield, timestep, jnp.zeros_like(liquid[..., 0]))
    n = liquid.shape[-1]
    idx = jnp.arange(n)
    def locate(depth):
        inside = (depth[..., None] >= grid.interfaces[:-1]) & (depth[..., None] < grid.interfaces[1:])
        return jnp.min(jnp.where(inside, idx, n-1), axis=-1)
    kf, kp = locate(frost), locate(perched)
    active = (idx >= kp[..., None]) & (idx < kf[..., None]) & (frost > perched)[..., None]
    width = jnp.sum(jnp.where(active, grid.thickness, 0.), axis=-1)
    conductivity = jnp.sum(jnp.where(active, hk*grid.thickness, 0.), axis=-1)/jnp.where(width > 0., width, 1.)
    requested = scalar*jnp.sin(slope*jnp.pi/180.)*conductivity*jnp.maximum(frost-perched, 0.)
    sy = jnp.maximum(minimum[..., None],
        poro*(1.-(1.+1000.*perched[..., None]/suction)**(-1./exponent)))
    thickness = jnp.where(idx == kp[..., None], grid.interfaces[1:]-perched[..., None], grid.thickness)
    capacity = jnp.where(active, jnp.maximum(sy*thickness*1000., 0.), 0.)
    # Equivalent to the source loop subtracting each removal from drainage_tot.
    before = jnp.cumsum(capacity, axis=-1)-capacity
    removed = jnp.minimum(capacity, jnp.maximum(requested[..., None]*dt[..., None]-before, 0.))
    remaining = liquid-removed
    drained = jnp.sum(removed, axis=-1)
    drainage = drained/dt
    heat = jnp.sum(4188.*removed*(t-273.15), axis=-1)/dt
    water_residual = jnp.sum(remaining-liquid, axis=-1)+drained
    energy_residual = jnp.sum(4188.*(remaining-liquid)*(t-273.15), axis=-1)+heat*dt
    valid = (grid.valid & hydraulics_valid(hydraulics)
        & jnp.isfinite(frost) & jnp.isfinite(perched)
        & (perched >= 0.) & (frost >= 0.) & (frost <= grid.interfaces[-1]) & (perched <= grid.interfaces[-1])
        & jnp.isfinite(slope) & (slope >= 0.) & (slope <= 90.)
        & jnp.isfinite(scalar) & (scalar >= 0.)
        & jnp.isfinite(minimum) & (minimum > 0.) & jnp.all(minimum[..., None] <= poro, axis=-1)
        & jnp.isfinite(dt) & (dt > 0.)
        & jnp.all(jnp.isfinite(t) & jnp.isfinite(liquid) & (liquid >= 0.)
                  & jnp.isfinite(ice) & (ice >= 0.) & (remaining >= 0.)
                  & (liquid/1000.+ice/917. <= poro*grid.thickness+1e-12)
                  & ((removed == 0.) | (t > 273.15)), axis=-1)
        & jnp.isfinite(water_residual) & (jnp.abs(water_residual) < 1e-9)
        & jnp.isfinite(energy_residual) & (jnp.abs(energy_residual) < 1e-6))
    return PerchedDrainage(SoilState(t, remaining, ice), drainage, requested,
                          removed, heat, water_residual, energy_residual, valid)
