"""Ground-area aggregation of distinct soil, snow and pond exchange surfaces."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .soil_surface import ground_exchange,GroundExchange
from .aerodynamics import CanopyTransfer


class GroundTiles(NamedTuple):
    fraction: jax.Array  # sums to one on trailing tile axis
    temperature: jax.Array  # K per tile
    humidity: jax.Array  # kg/kg per tile
    emissivity: jax.Array
    litter_resistance: jax.Array = 0.
    evaporation_beta: jax.Array = 1.
    vapor_resistance: jax.Array = 0.
    evaporation_limit: jax.Array | None = None  # mm/s per TILE area, positive cap


class TileBoundary(NamedTuple):
    temperature: jax.Array  # area-mean temperature for sensible heat mixing
    emissivity: jax.Array
    radiative_temperature: jax.Array
    vapor_conductance: jax.Array  # sum(fraction * tile conductance), m/s
    vapor_source: jax.Array  # sum(fraction * tile conductance * humidity)
    tile_vapor_conductance: jax.Array  # local m/s, no area factor
    valid: jax.Array


def _payload(tiles):
    f,t,q,e,l,b,r=jnp.broadcast_arrays(*tiles[:7])
    active=f>0.
    values=GroundTiles(f,jnp.where(active,t,273.15),jnp.where(active,q,0.),
        jnp.where(active,e,1.),jnp.where(active,l,0.),jnp.where(active,b,1.),
        jnp.where(active,r,0.),None if tiles.evaporation_limit is None else jnp.where(active,tiles.evaporation_limit,0.))
    valid=jnp.all(jnp.isfinite(f)&(f>=0.)&(f<=1.),axis=-1)&(jnp.abs(jnp.sum(f,axis=-1)-1.)<1e-12)
    valid &= jnp.all(~active|(jnp.isfinite(t)&(t>0.)&jnp.isfinite(q)&(q>=0.)&(q<1.)
        &jnp.isfinite(e)&(e>=0.)&(e<=1.)&jnp.isfinite(l)&(l>=0.)&jnp.isfinite(b)&(b>=0.)&(b<=1.)
        &jnp.isfinite(r)&(r>=0.)),axis=-1)
    if tiles.evaporation_limit is not None:
        cap=jnp.asarray(tiles.evaporation_limit)
        valid &= jnp.all(~active|(jnp.isfinite(cap)&(cap>=0.)),axis=-1)
    return values,valid


def tile_boundary(tiles,transfer,canopy_humidity,air_density,*,model='beta'):
    """Shared below-canopy transfer; separate tile vapor/dew/supply branches."""
    x,valid=_payload(tiles)
    resistance=jnp.asarray(transfer.vapor_below)[...,None]
    dew=x.humidity-jnp.asarray(canopy_humidity)[...,None]<0.
    if model=='beta':
        conductance=jnp.where(dew,1.,x.evaporation_beta)/(resistance+x.litter_resistance)
    elif model=='resistance':
        conductance=jnp.where(dew,1./(resistance+x.litter_resistance),1./(resistance+x.vapor_resistance))
    else:raise ValueError('unsupported soil evaporation model')
    if x.evaporation_limit is not None:
        potential=jnp.asarray(air_density)[...,None]*jnp.maximum(x.humidity-jnp.asarray(canopy_humidity)[...,None],0.)
        conductance=jnp.where(dew,conductance,jnp.minimum(conductance,x.evaporation_limit/jnp.maximum(potential,1e-30)))
    weighted=x.fraction*conductance
    emissivity=jnp.sum(x.fraction*x.emissivity,axis=-1)
    fourth=jnp.sum(x.fraction*x.emissivity*x.temperature**4,axis=-1)
    radiative=jnp.where(emissivity>0.,fourth/jnp.where(emissivity>0.,emissivity,1.),273.15**4)**.25
    valid &= (transfer.valid&jnp.isfinite(transfer.vapor_below)&(transfer.vapor_below>0.)
        &jnp.isfinite(transfer.heat_below)&(transfer.heat_below>0.)&jnp.isfinite(air_density)&(air_density>0.)
        &jnp.isfinite(canopy_humidity)&(canopy_humidity>=0.)&(canopy_humidity<1.)
        &jnp.all(jnp.isfinite(conductance)&(conductance>=0.),axis=-1)
        &jnp.isfinite(radiative)&jnp.isfinite(fourth))
    return TileBoundary(jnp.sum(x.fraction*x.temperature,axis=-1),emissivity,radiative,
        jnp.sum(weighted,axis=-1),jnp.sum(weighted*x.humidity,axis=-1),conductance,valid)


class FractionalGroundExchange(NamedTuple):
    local: GroundExchange  # per tile area; trailing tile axis
    total: GroundExchange  # per column area
    valid: jax.Array


def column_ground_exchange(patches, patch_weight):
    """Reduce patch heat and vapor fluxes at a common ground trial state.

    Fluxes have a leading patch axis. The local result retains the trailing
    ground-tile axis so soil, snow and pond can receive separate boundaries.
    """
    weight = jnp.asarray(patch_weight)
    if weight.ndim != 1 or patches.valid.shape != weight.shape:
        raise ValueError('one column weight per ground-exchange patch required')
    active = weight > 0.
    valid = (jnp.all(jnp.isfinite(weight) & (weight >= 0.))
             & (jnp.abs(jnp.sum(weight) - 1.) < 1e-12)
             & jnp.all(~active | patches.valid))
    local = [jnp.sum(weight[:, None] * jnp.where(active[:, None], x, 0.), axis=0)
             for x in patches.local[:-1]]
    total = [jnp.sum(weight * jnp.where(active, x, 0.)) for x in patches.total[:-1]]
    local_valid = jnp.all(~active[:, None] | patches.local.valid, axis=0) & valid
    return FractionalGroundExchange(
        GroundExchange(*local, local_valid), GroundExchange(*total, valid), valid)


def fractional_ground_exchange(tiles,absorbed_shortwave,canopy_temperature,canopy_air_temperature,
        canopy_humidity,transfer,incoming_longwave,air_density,canopy_emissivity,*,
        latent_heat=2.501e6,model='beta'):
    """Exchange per tile with one canopy-air state, then integrate by area."""
    x,valid=_payload(tiles)
    expand=lambda value:jnp.asarray(value)[...,None]
    absorbed_shortwave=jnp.where(x.fraction>0.,absorbed_shortwave,0.)
    latent_heat=jnp.where(x.fraction>0.,latent_heat,2.501e6)
    local=ground_exchange(x.temperature,x.humidity,expand(canopy_temperature),expand(canopy_air_temperature),
        expand(canopy_humidity),jax.tree.map(expand,transfer),absorbed_shortwave,expand(incoming_longwave),
        expand(air_density),expand(canopy_emissivity),x.emissivity,litter_resistance=x.litter_resistance,
        soil_beta=x.evaporation_beta,soil_resistance=x.vapor_resistance,soil_evaporation_model=model,
        latent_heat=latent_heat,evaporation_limit=x.evaporation_limit)
    valid &= jnp.all((x.fraction==0.)|local.valid,axis=-1)
    fluxes=[jnp.sum(x.fraction*jnp.where(x.fraction>0.,value,0.),axis=-1) for value in local[:-1]]
    total=GroundExchange(*fluxes,valid)
    return FractionalGroundExchange(local,total,valid)


class CanopyMosaic(NamedTuple):
    fraction: jax.Array  # vegetated area / shared column area
    bare_transfer: CanopyTransfer  # below resistances connect ground directly to atmosphere
    bare_absorbed_shortwave: jax.Array  # trailing soil/snow/pond, W/m2 BARE tile area
    bare_air_temperature: jax.Array | None = None


def mosaic_ground_exchange(vegetated,tiles,mosaic,canopy_temperature,air_temperature,
        air_humidity,incoming_longwave,air_density,latent_heat=2.501e6):
    """Mix vegetated and direct-atmosphere bare exchange on shared ground tiles."""
    f=jnp.asarray(mosaic.fraction)
    air_temperature=air_temperature if mosaic.bare_air_temperature is None else mosaic.bare_air_temperature
    bare=fractional_ground_exchange(tiles,mosaic.bare_absorbed_shortwave,canopy_temperature,
        air_temperature,air_humidity,mosaic.bare_transfer,incoming_longwave,air_density,0.,latent_heat=latent_heat)
    valid=((f==0.)|vegetated.valid)&bare.valid&jnp.isfinite(f)&(f>=0.)&(f<=1.)
    def mix(v, b, fraction):
        return fraction*jnp.where(fraction>0.,v,0.)+(1.-fraction)*b
    local=GroundExchange(*(mix(v,b,f[...,None]) for v,b in zip(vegetated.local[:-1],bare.local[:-1])),
        ((f[...,None]==0.)|vegetated.local.valid)&bare.local.valid)
    total=GroundExchange(*(mix(v,b,f) for v,b in zip(vegetated.total[:-1],bare.total[:-1])),valid)
    return FractionalGroundExchange(local,total,valid)
