"""Clapp–Hornberger hydraulics and non-hydraulic root stress/uptake."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SoilHydraulics(NamedTuple):
    porosity: jax.Array  # m3/m3
    saturated_conductivity: jax.Array  # mm/s
    saturated_suction: jax.Array  # positive mm water
    exponent: jax.Array  # Clapp–Hornberger b


def clapp_hornberger(saturation,saturated_conductivity,saturated_suction,exponent,impedance=1.):
    """Source soil_hk/soil_suction; caller supplies 0<s<=1, valid parameters.

    Return conductivity (mm/s), negative suction (mm) and both ds derivatives.
    No artificial clipping is applied to this elementary reference equation.
    """
    k=impedance*saturated_conductivity*saturation**(2.*exponent+3.)
    psi=-saturated_suction*saturation**(-exponent)
    return k,psi,(2.*exponent+3.)*k/saturation,-exponent*psi/saturation


def hydraulics_valid(params):
    result=jnp.all(jnp.isfinite(params.porosity)&(params.porosity>0.)&(params.porosity<1.),axis=-1)
    for x in params[1:]:result &= jnp.all(jnp.isfinite(x)&(x>0.),axis=-1)
    return result


def root_profile(interfaces,a,b,*,active_layers=None):
    """FATES two-exponential profile normalized over the active prefix.

    a/b use 1/m. Swapping them is forward-equivalent. Mass within the active
    finite column is normalized; the tail below that column is excluded.
    """
    edges=jnp.asarray(interfaces)
    if edges.ndim!=1 or edges.shape[0]<2:raise ValueError('root interfaces must be a nonempty one-dimensional grid')
    n=edges.shape[-1]-1
    count=n if active_layers is None else jnp.asarray(active_layers)
    if not jnp.issubdtype(jnp.asarray(count).dtype,jnp.integer):raise ValueError('active_layers must be integer')
    a,b=jnp.asarray(a)[...,None],jnp.asarray(b)[...,None]
    fractions=.5*(jnp.exp(-a*edges[:-1])+jnp.exp(-b*edges[:-1])
                   -jnp.exp(-a*edges[1:])-jnp.exp(-b*edges[1:]))
    fractions=jnp.where(jnp.arange(n)<jnp.asarray(count)[...,None],fractions,0.)
    total=jnp.sum(fractions,axis=-1,keepdims=True)
    fraction=fractions/jnp.where(total>0.,total,1.)
    a,b=a[...,0],b[...,0]
    correction=jnp.where(total[...,0]>0.,1.-jnp.sum(fraction,axis=-1),0.)
    fraction=fraction+jax.nn.one_hot(jnp.argmax(fraction,axis=-1),n)*correction[...,None]
    valid=(jnp.isfinite(a)&(a>=0.)&jnp.isfinite(b)&(b>=0.)&((a+b)>0.)
           &(count>=0)&(count<=n)&jnp.all(jnp.isfinite(edges))&jnp.all(jnp.diff(edges)>0.))
    return jnp.where(jnp.asarray(valid)[...,None],fraction,jnp.nan)


class RootUptake(NamedTuple):
    stress: jax.Array
    fractions: jax.Array
    sink: jax.Array  # mm/s by layer
    unmet_demand: jax.Array  # mm/s; not silently removed from canopy transpiration
    valid: jax.Array


def root_uptake(suction,temperature,liquid_volume,porosity,root_fractions,
                 transpiration,closing_suction,opening_suction,*,effective_porosity=None):
    """Liquid/unfrozen branch of FATES btran_ed; suctions negative mm water.

    No availability redistribution is invented. The column solver rejects
    water extraction that cannot be supplied. If all roots are stressed, the
    positive unmet demand must invalidate a coupled canopy/soil result.
    """
    closing=jnp.asarray(closing_suction)[...,None]
    opening=jnp.asarray(opening_suction)[...,None]
    psi=jnp.maximum(suction,closing)
    efficiency=1. if effective_porosity is None else effective_porosity/porosity
    activity=jnp.minimum(efficiency*(psi-closing)/(opening-closing),1.)
    wet=(liquid_volume>0.)&(temperature>271.15)  # tfrz + source soil_tfrz_thresh (-2 K)
    weighted=jnp.where(wet,root_fractions*activity,0.)
    stress=jnp.sum(weighted,axis=-1)
    fractions=weighted/jnp.where(stress>1e-30,stress,1.)[...,None]
    sink=fractions*jnp.asarray(transpiration)[...,None]
    unmet=jnp.where(stress>1e-30,0.,transpiration)
    valid=(jnp.isfinite(transpiration)&(transpiration>=0.)&jnp.isfinite(stress)
           &(closing_suction<opening_suction)&(opening_suction<0.)
           &jnp.all(jnp.isfinite(root_fractions)&(root_fractions>=0.),axis=-1)
           &jnp.all(jnp.isfinite(suction)&jnp.isfinite(temperature)&jnp.isfinite(liquid_volume)
                    &(liquid_volume>=0.)&jnp.isfinite(porosity)&(porosity>0.),axis=-1))
    valid &= jnp.isfinite(closing_suction)&jnp.isfinite(opening_suction)
    if effective_porosity is not None:
        valid &= jnp.all(jnp.isfinite(effective_porosity)&(effective_porosity>=0.)&(effective_porosity<=porosity),axis=-1)
    return RootUptake(stress,fractions,sink,unmet,valid)
