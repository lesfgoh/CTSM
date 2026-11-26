"""Source pond freezing adjustment and conservative ice transfer to snow."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SnowLayers
from .phase_change import decode_enthalpy


class SourcePondFreezing(NamedTuple):
    liquid: jax.Array
    ice: jax.Array
    temperature: jax.Array
    latent_heat: jax.Array  # source xmf_h2osfc W/m2, negative for freezing
    valid: jax.Array


def source_pond_freezing(water,temperature,fraction,heat_capacity,flux_derivative,timestep):
    """PhaseChangeH2osfc mass/T/xmf branch before snow mixing.

    Capacity and flux derivative retain the host area normalization. This
    intentionally preserves the source use of LIQUID capacity to cool fully
    frozen pond water. It is a source reference kernel, not the conservative
    ice enthalpy representation used by route_surface_water.
    """
    water,t,f,cap,d,dt=jnp.broadcast_arrays(water,temperature,fraction,heat_capacity,flux_derivative,timestep)
    active=(f>0.)&(t<=273.15)
    increment=273.15-t
    hm=f*(d*increment-increment*cap/dt)
    xm=hm*dt/333700.
    remaining=water+xm
    partial=remaining>=0.
    frozen=jnp.where(active,jnp.where(partial,-xm,water),0.)
    liquid=water-frozen
    cold=273.15-remaining*333700./jnp.where(dt*d-cap!=0.,dt*d-cap,1.)
    final_t=jnp.where(active,jnp.where(partial,273.15,cold),t)
    latent=jnp.where(active,jnp.where(partial,hm,hm-f*remaining*333700./dt),0.)
    valid=(jnp.isfinite(water)&(water>=0.)&jnp.isfinite(t)&(t>0.)
        &jnp.isfinite(f)&(f>=0.)&(f<=1.)&jnp.isfinite(cap)&(cap>0.)
        &jnp.isfinite(d)&(d<=0.)&jnp.isfinite(dt)&(dt>0.)
        &jnp.isfinite(final_t)&(final_t>0.)&jnp.isfinite(liquid)&(liquid>=0.)
        &jnp.isfinite(frozen)&(frozen>=0.))
    return SourcePondFreezing(liquid,frozen,final_t,latent,valid)


def add_surface_ice(snow,water,energy):
    """Add frozen pond mass/enthalpy to the bottom active snow layer.

    Bulk snow is the no-layer case. Dense ice occupies water/917 metres; the
    combined layer must also accommodate any refreezing volume expansion.
    Fixed snow capacities and active masks are retained.
    """
    mass,heat=jnp.broadcast_arrays(water,energy)
    if isinstance(snow,SnowLayers):
        active=snow.water>0.
        idx=jnp.max(jnp.where(active,jnp.arange(snow.water.shape[-1]),0),axis=-1)
        weights=jax.nn.one_hot(idx,snow.water.shape[-1])
        new_mass=snow.water+mass[...,None]*weights
        new_energy=snow.enthalpy+heat[...,None]*weights
        depth=snow.depth+(mass/917.)[...,None]*weights
    else:
        new_mass=snow.water+mass
        new_energy=snow.enthalpy+heat
        depth=snow.depth+mass/917.
    phase=decode_enthalpy(new_mass,new_energy)
    depth=jnp.maximum(depth,phase.liquid/1000.+phase.ice/917.)
    new=snow._replace(water=new_mass,enthalpy=new_energy,depth=depth)
    valid=(jnp.isfinite(mass)&(mass>=0.)&jnp.isfinite(heat)
        &((mass>0.)|(heat==0.))&(heat<=-333700.*mass+1e-8))
    if isinstance(snow,SnowLayers):
        valid &= jnp.all(phase.valid&jnp.isfinite(snow.depth)&(snow.depth>=0.),axis=-1)
    else:valid &= phase.valid&jnp.isfinite(snow.depth)&(snow.depth>=0.)
    return new,valid
