"""Source SurfaceRadiation redistribution of cached SNICAR absorption."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SnowLayerShortwave(NamedTuple):
    absorbed: jax.Array  # (...,fixed bottom-aligned snow slots + ground), W/m2
    current_absorbed: jax.Array  # (...,current top-down prefix + ground), W/m2
    cached_active_sum: jax.Array
    subsurface_fraction: jax.Array  # source diagnostic BEFORE fallback redistribution
    penetrating: jax.Array  # mean ground absorbed minus current top snow-layer absorbed
    redistributed: jax.Array
    residual: jax.Array
    valid: jax.Array


def _bottom_align(values,count):
    n=values.shape[-1]
    index=jnp.arange(n)-(n-count[...,None])
    return jnp.where(index>=0,jnp.take_along_axis(values,jnp.clip(index,0,n-1),axis=-1),0.)


def snow_layer_shortwave(absorption,cached_active,active,direct,diffuse,
                          ground_absorbed,snow_absorbed,snow_depth,*,
                          subgrid_fluxes=True,lake=False):
    """Map the preceding albedo record onto current snow layers.

    Cached absorption has (...,capacity+soil,stream,VIS/NIR). Both activity
    masks use top-down prefixes. Source coefficients instead use fixed bottom
    indices: first align the cache to those indices, then apply current snl.
    Input streams are canopy-transmitted W/m2 at the ground. Ground/snow
    totals are the SurfaceRadiation mean and snow-area absorption respectively.
    Output area is the same as snow_absorbed; the caller performs any flux-
    fraction conversion exactly once before the snow-covered heat solve.

    Source fallback is intentional: sum mismatches >1e-5 W/m2 redistribute
    to 60/40 snow/soil for one layer, or 75/25 to the top two snow layers.
    Without subgrid fluxes (or on lakes), shallow snow overrides that split.
    """
    absorption=jnp.asarray(absorption)
    if absorption.ndim<3 or absorption.shape[-2:]!=(2,2) or absorption.shape[-3]<2:
        raise ValueError('absorption needs layer+soil,stream,VIS/NIR axes')
    n=absorption.shape[-3]-1
    cached=jnp.asarray(cached_active,bool);current=jnp.asarray(active,bool)
    if cached.shape[-1:]!=(n,) or current.shape[-1:]!=(n,):
        raise ValueError('cached/current layer masks must match capacity')
    direct,diffuse=jnp.asarray(direct),jnp.asarray(diffuse)
    if direct.shape[-1:]!=(2,) or diffuse.shape[-1:]!=(2,):raise ValueError('streams need VIS/NIR')
    batch=jnp.broadcast_shapes(absorption.shape[:-3],cached.shape[:-1],current.shape[:-1],
        direct.shape[:-1],diffuse.shape[:-1],jnp.shape(ground_absorbed),jnp.shape(snow_absorbed),jnp.shape(snow_depth))
    absorption=jnp.broadcast_to(absorption,batch+(n+1,2,2))
    cached=jnp.broadcast_to(cached,batch+(n,));current=jnp.broadcast_to(current,batch+(n,))
    count=jnp.sum(current,axis=-1);oldcount=jnp.sum(cached,axis=-1)
    streams=jnp.stack((jnp.broadcast_to(direct,batch+(2,)),jnp.broadcast_to(diffuse,batch+(2,))),axis=-2)
    mean,snow,depth=[jnp.broadcast_to(jnp.asarray(x),batch) for x in (ground_absorbed,snow_absorbed,snow_depth)]
    # Ignore unused cache padding and all coefficients in the no-layer branch.
    needed=jnp.concatenate((cached,jnp.ones_like(cached[...,:1])),axis=-1)&(count>0)[...,None]
    safe=jnp.where(needed[...,None,None],absorption,0.)
    cached_flux=jnp.sum(safe*streams[...,None,:,:],axis=(-2,-1))
    fixed=jnp.concatenate((_bottom_align(cached_flux[...,:n],oldcount),cached_flux[...,n:]),axis=-1)
    fixed=jnp.where((count>0)[...,None],fixed,jnp.zeros_like(fixed).at[...,-1].set(mean))
    slot=jnp.arange(n+1)
    current_fixed=slot>=(n-count[...,None])
    active_sum=jnp.sum(jnp.where(current_fixed,fixed,0.),axis=-1)
    subsurface=jnp.sum(jnp.where(slot>(n-count[...,None]),fixed,0.),axis=-1)
    subsurface=jnp.where((count>0)&(active_sum!=0),subsurface/jnp.where(active_sum!=0,active_sum,1.),0.)
    mismatch=(count>0)&(jnp.abs(active_sum-snow)>1e-5)
    top=n-count
    fallback=jnp.zeros_like(fixed)
    one=count==1
    fallback=fallback.at[...,n-1].set(jnp.where(one,.6*snow,0.))
    fallback=fallback.at[...,n].set(jnp.where(one,.4*snow,0.))
    fallback+=jnp.where((count>1)[...,None],
        jnp.where(slot==top[...,None],.75*snow[...,None],jnp.where(slot==(top+1)[...,None],.25*snow[...,None],0.)),0.)
    fixed=jnp.where(mismatch[...,None],fallback,fixed)
    shallow=(count>0)&(~jnp.asarray(subgrid_fluxes)|jnp.asarray(lake))&(depth<.10)
    shallow_flux=jnp.where(slot==top[...,None],jnp.where(one,mean,.75*mean)[...,None],
        jnp.where((slot==(top+1)[...,None])&(count>1)[...,None],.25*mean[...,None],0.))
    fixed=jnp.where(shallow[...,None],shallow_flux,fixed)
    residual=jnp.sum(fixed,axis=-1)-snow
    indices=jnp.clip(jnp.arange(n)+(n-count[...,None]),0,n-1)
    prefix=jnp.where(current,jnp.take_along_axis(fixed[...,:n],indices,axis=-1),0.)
    mapped=jnp.concatenate((prefix,fixed[...,n:]),axis=-1)
    topflux=jnp.take_along_axis(fixed,jnp.clip(top,0,n)[...,None],axis=-1)[...,0]
    valid=jnp.all(~cached[...,1:]|cached[...,:-1],axis=-1)&jnp.all(~current[...,1:]|current[...,:-1],axis=-1)&\
        jnp.all(jnp.where(needed[...,None,None],jnp.isfinite(absorption),True),axis=(-3,-2,-1))&\
        jnp.all(jnp.isfinite(streams)&(streams>=0),axis=(-2,-1))&\
        jnp.isfinite(mean)&(mean>=0)&jnp.isfinite(snow)&(snow>=0)&jnp.isfinite(depth)&(depth>=0)&\
        jnp.isfinite(residual)&(jnp.abs(residual)<=1e-5)
    return SnowLayerShortwave(fixed,mapped,active_sum,subsurface,mean-topflux,mismatch|shallow,residual,valid)
