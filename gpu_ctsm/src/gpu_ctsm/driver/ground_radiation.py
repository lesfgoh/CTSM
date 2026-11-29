"""Cached Norman/SNICAR forcing on current snow/soil/pond flux areas."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeophys.ground_albedo import ground_shortwave
from ..radiation.ground_budget import GroundShortwaveBudget,ground_shortwave_budget
from ..radiation.snow_absorption import SnowLayerShortwave,snow_layer_shortwave
from ..state.radiation import RadiationClock


class CachedRadiationInputs(NamedTuple):
    clock: RadiationClock
    direct: jax.Array  # current atmospheric VIS/NIR fluxes, W/m2
    diffuse: jax.Array


class CachedGroundForcing(NamedTuple):
    vegetated_absorbed: jax.Array  # (...,soil/snow/pond), per vegetated tile area
    bare_absorbed: jax.Array  # per bare tile area
    column_absorbed: jax.Array  # canopy/bare mixture, per ground-type tile area
    transmitted_direct: jax.Array  # (...,VIS/NIR), column area, before soil/snow albedo
    transmitted_diffuse: jax.Array
    budget: GroundShortwaveBudget
    layers: SnowLayerShortwave  # per snow-covered tile area, already canopy/bare mixed
    valid: jax.Array


def cached_ground_forcing(clock,direct,diffuse,vegetated_fraction,fraction,snow_active,snow_depth,*,
                          budget_policy='strict',validity_policy='strict'):
    """Apply held optics to current geometry, retaining both SW journals.

    Atmospheric fluxes have VIS/NIR axes; fraction has soil/snow/pond axes.
    snow_active is the current explicit layer prefix, independent of the
    cached RT prefix (including cold uninitialized coefficient slots).
    Source policy verifies cached optical reconstruction but uses current
    flux-area absorption for thermal forcing, with an explicit area exchange.
    It never refreshes albedo, normalizes forcing or changes the cached clock.
    """
    if clock.ground is None or clock.snow is None:raise ValueError('cached ground forcing requires ground and SNICAR clock state')
    if validity_policy not in ('strict','source'):raise ValueError('unknown optical validity policy')
    direct,diffuse=jnp.broadcast_arrays(jnp.asarray(direct),jnp.asarray(diffuse))
    if direct.shape[-1:]!=(2,):raise ValueError('forcing needs VIS/NIR axes')
    active=jnp.asarray(snow_active,bool)
    resolved=jnp.any(active,axis=-1)
    ground=clock.ground._replace(resolved_snow=resolved)
    vegetated=ground_shortwave(ground,direct,diffuse,radiation=clock.response)
    dark = (clock.geometry.coszen <= 0.) & ~jnp.asarray(clock.initial_defaults)
    bare_direct = jnp.where(dark[..., None], 0., direct)
    bare_diffuse = jnp.where(dark[..., None], 0., diffuse)
    bare=ground_shortwave(ground,bare_direct,bare_diffuse)
    fv=jnp.asarray(vegetated_fraction)
    column=fv[...,None]*vegetated.absorbed+(1.-fv[...,None])*bare.absorbed
    beam=clock.response.ground_direct[...,0,:]*direct+clock.response.ground_direct[...,1,:]*diffuse
    scattered=clock.response.ground_diffuse[...,0,:]*direct+clock.response.ground_diffuse[...,1,:]*diffuse
    td=fv[...,None]*beam+(1.-fv[...,None])*bare_direct
    ti=fv[...,None]*scattered+(1.-fv[...,None])*bare_diffuse
    # This optical expectation comes from the held NORMALIZED response,
    # independently of the current tile reconstruction checked below.
    optical_veg=jnp.sum(clock.response.ground_absorption[...,0,:]*direct+
                        clock.response.ground_absorption[...,1,:]*diffuse,axis=-1)
    optical=fv*optical_veg+(1.-fv)*bare.mean_absorbed
    budget=ground_shortwave_budget(column,fraction,optical,policy=budget_policy,
        cached_snow_fraction=ground.snow_fraction)
    layers=snow_layer_shortwave(clock.snow.absorption,clock.snow.active,active,td,ti,
        optical,column[...,1],snow_depth,subgrid_fluxes=ground.subgrid_fluxes)
    quality=True
    if validity_policy=='strict':
        quality=clock.response.physical_valid&(~jnp.asarray(clock.snow_initialized)|clock.snow.physical_valid)
    valid=vegetated.valid&bare.valid&clock.snow.valid&budget.valid&layers.valid&quality&\
        jnp.isfinite(fv)&(fv>=0)&(fv<=1)
    return CachedGroundForcing(vegetated.absorbed,bare.absorbed,column,td,ti,budget,layers,valid)
