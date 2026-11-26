"""Source SnowAge_grain microphysics on a fixed-capacity snow layer prefix."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class GrainParameters(NamedTuple):
    minimum: float
    fresh_maximum: float
    refrozen: float
    growth_scale: float
    wet_coefficient: float


class GrainFits(NamedTuple):
    tau: jax.Array  # density, gradient, temperature
    kappa: jax.Array
    drdt0: jax.Array


class GrainUpdate(NamedTuple):
    radius: jax.Array
    temperature_gradient: jax.Array
    lookup_indices: jax.Array  # zero based density, gradient, temperature
    unresolved_radius: jax.Array
    valid: jax.Array


def fresh_snow_radius(air_temperature, params):
    fraction=jnp.clip((jnp.asarray(air_temperature)-243.15)/30.,0.,1.)
    return jnp.where(params.fresh_maximum<=params.minimum,params.minimum,
                     params.minimum+(params.fresh_maximum-params.minimum)*fraction)


def _nint(x):
    return (jnp.sign(x)*jnp.floor(jnp.abs(x)+.5)).astype(jnp.int32)


def age_snow_grains(radius, temperature, thickness, liquid, ice, refreeze_rate,
                    active, snow_fraction, soil_temperature, soil_thickness,
                    snowfall_rate, air_temperature, dt, fits, params, *,
                    unresolved_snow=0., previous_unresolved_radius=0.):
    """Age accepted snow layers before the end-of-record albedo update.

    Layer fields have shape (..., layer), active must be a contiguous prefix.
    Water masses/rates are per column (kg/m2, kg/m2/s); thickness is local
    snow-covered depth (m). Fits follow the source rounded lookup, not smooth
    interpolation. Padded values may be NaN and return zero diagnostics.
    Unresolved snow retains its separate source minimum-radius rule.
    """
    arrays=jnp.broadcast_arrays(*[jnp.asarray(x) for x in
        (radius,temperature,thickness,liquid,ice,refreeze_rate,active)])
    r,t,dz,l,i,fr,mask=arrays; mask=mask.astype(bool)
    batch=r.shape[:-1]; n=r.shape[-1]
    if n<1: raise ValueError('snow layer capacity must be positive')
    def col(x): return jnp.broadcast_to(jnp.asarray(x),batch)
    sf,st,sd,snow,at,step,unres,oldunres=map(col,(snow_fraction,soil_temperature,
        soil_thickness,snowfall_rate,air_temperature,dt,unresolved_snow,previous_unresolved_radius))
    domain=jnp.all(jnp.where(mask,jnp.isfinite(r)&jnp.isfinite(t)&jnp.isfinite(dz)&
        jnp.isfinite(l)&jnp.isfinite(i)&jnp.isfinite(fr)&(dz>0)&(l>=0)&(i>=0)&(l+i>0)&(t>0),True),axis=-1)
    prefix=jnp.all(~mask[...,1:]|mask[...,:-1],axis=-1)
    has=jnp.any(mask,axis=-1)
    valid=domain&prefix&jnp.isfinite(step)&(step>=0)&jnp.isfinite(at)&(at>0)&\
        jnp.isfinite(snow)&jnp.isfinite(unres)&(unres>=0)&jnp.isfinite(oldunres)&\
        jnp.where(has,jnp.isfinite(sf)&(sf>0)&(sf<=1)&jnp.isfinite(st)&(st>0)&jnp.isfinite(sd)&(sd>0),True)
    # Safe inactive operands prevent NaNs and zero-mass divisions in AD.
    r=jnp.where(mask,r,params.minimum);t=jnp.where(mask,t,260.)
    dz=jnp.where(mask,dz,1.);l=jnp.where(mask,l,0.);i=jnp.where(mask,i,1.)
    fr=jnp.where(mask,fr,0.)
    nextmask=jnp.concatenate((mask[...,1:],jnp.zeros_like(mask[...,:1])),axis=-1)
    nextt=jnp.concatenate((t[...,1:],st[...,None]),axis=-1)
    nextdz=jnp.concatenate((dz[...,1:],sd[...,None]),axis=-1)
    nextt=jnp.where(nextmask,nextt,st[...,None])
    nextdz=jnp.where(nextmask,nextdz,sd[...,None])
    bottom=(nextt*dz+t*nextdz)/(dz+nextdz)
    prevt=jnp.concatenate((t[...,:1],t[...,:-1]),axis=-1)
    prevdz=jnp.concatenate((dz[...,:1],dz[...,:-1]),axis=-1)
    top=(prevt*dz+t*prevdz)/(dz+prevdz)
    top=top.at[...,0].set(t[...,0])
    cdz=jnp.where(mask,jnp.where(has,sf,1.)[...,None]*dz,1.)
    gradient=jnp.abs((top-bottom)/cdz)
    rho=jnp.maximum(50.,(l+i)/cdz)
    ti=jnp.clip(_nint((t-223.)/5.),0,10)
    gi=jnp.clip(_nint(gradient/10.),0,30)
    ri=jnp.clip(_nint((rho-50.)/50.),0,7)
    tau,kappa,drdt0=[jnp.asarray(x)[ri,gi,ti] for x in fits]
    r=jnp.maximum(r,params.minimum)
    dry=drdt0*(tau/(r-params.minimum+tau))**(1./kappa)*step[...,None]/3600.
    fraction=jnp.minimum(.1,l/(l+i))
    wet=1e18*step[...,None]*params.wet_coefficient*fraction**3/(4*jnp.pi*r*r)
    growth=(dry+wet)*params.growth_scale
    new=jnp.zeros_like(r).at[...,0].set(jnp.maximum(0.,snow*step)/(l[...,0]+i[...,0]))
    refrozen=jnp.maximum(0.,fr*step[...,None])/(l+i)
    total=new+refrozen
    refrozen=jnp.where(total>1,refrozen/jnp.maximum(total,1.),refrozen)
    new=jnp.where(total>1,1.-refrozen,new)
    old=jnp.where(total>1,0.,1.-refrozen-new)
    result=jnp.clip((r+growth)*old+fresh_snow_radius(at,params)[...,None]*new+
                     params.refrozen*refrozen,params.minimum,1500.)
    p=jnp.asarray(params)
    valid=valid&jnp.all(jnp.isfinite(p))&(params.minimum>0)&(params.minimum<=1500)&\
        (params.refrozen>=0)&(params.growth_scale>=0)&(params.wet_coefficient>=0)
    valid=valid&jnp.all(jnp.where(mask,jnp.isfinite(result)&jnp.isfinite(tau)&(tau>0)&
        jnp.isfinite(kappa)&(kappa>0)&jnp.isfinite(drdt0)&(drdt0>0),True),axis=-1)
    return GrainUpdate(jnp.where(mask,result,0.),jnp.where(mask,gradient,0.),
        jnp.where(mask[...,None],jnp.stack((ri,gi,ti),axis=-1),0),
        jnp.where(~has&(unres>0),params.minimum,oldunres),valid)
