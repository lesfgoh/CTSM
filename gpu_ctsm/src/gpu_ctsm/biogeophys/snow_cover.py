"""Ordinary-soil SwensonLawrence2012 snow-cover equations."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.snow_cover import SnowCoverState


class SnowCoverParameters(NamedTuple):
    accumulation_factor: jax.Array  # 1/mm
    melt_exponent: jax.Array  # source n_melt_coef/max(10 m, topo_std)
    maximum_integrated_snow: jax.Array  # source int_snow_max, mm


class SnowCoverUpdate(NamedTuple):
    state: SnowCoverState
    valid: jax.Array


def melt_fraction(water,integrated_snow,exponent,maximum_integrated_snow):
    """Source FracSnowDuringMelt; derivative chosen zero at clipped endpoints.

    Interior derivatives are analytic. The ratio boundaries are regime
    changes, not claims of globally smooth derivatives.
    """
    limited=jnp.minimum(integrated_snow,maximum_integrated_snow)
    ratio=water/jnp.where(limited>0.,limited,1.)
    inside=(ratio>0.)&(ratio<1.)
    safe=jnp.where(inside,ratio,.5)
    value=1.-(jnp.arccos(2.*safe-1.)/jnp.pi)**exponent
    value=jnp.where(ratio>=1.,1.,jnp.where(ratio<=0.,0.,value))
    valid=(jnp.isfinite(water)&(water>=0.)&jnp.isfinite(integrated_snow)&(integrated_snow>0.)
        &jnp.isfinite(exponent)&(exponent>0.)&jnp.isfinite(maximum_integrated_snow)&(maximum_integrated_snow>0.))
    return value,valid


def update_snow_cover(state,snow_water,previous_melt,new_snow,new_snow_density,parameters,*,
                      subgrid_fluxes=True,allow_unresolved=False):
    """UpdateSnowDepthAndFrac then AddNewsnowToIntsnow, ordinary soil only.

    snow_water is SWE BEFORE adding this step's new_snow (both mm).
    previous_melt is the source nonnegative melt indicator (positive enables
    the depletion curve). Depth uses the host covered-area convention.
    Integrated snow is a history index; it must never be added to water
    conservation budgets. Source's extra new_snow addition is preserved.
    No snow mass, enthalpy, layer thickness or compaction is changed here.
    """
    p=parameters
    swe,melt,new,density,albedo,old_flux,depth,history,a,n,maximum=jnp.broadcast_arrays(
        snow_water,previous_melt,new_snow,new_snow_density,*state,*p)
    use_melt=(swe>0.)&(melt>0.)
    depleted,melt_valid=melt_fraction(jnp.where(use_melt,swe,.5),
        jnp.where(use_melt,history,1.),n,maximum)
    fraction=jnp.where(swe==0.,0.,jnp.where(use_melt,depleted,albedo))
    fraction=fraction+jnp.where(new>0.,jnp.tanh(a*new)*(1.-fraction),0.)
    flux=fraction if subgrid_fluxes else jnp.where(fraction>0.,1.,0.)
    added_depth=new/(density*jnp.where(flux>0.,flux,1.))
    depth=jnp.where(swe>0.,jnp.where(flux>0.,depth+added_depth,0.),
                    jnp.where(new>0.,added_depth,0.))
    # Preserve the local source's reset followed by another addition of snow.
    bounded=jnp.maximum(fraction,1e-6)
    distance=jnp.where(bounded<1.,1.-bounded,.5)
    denominator=jnp.where(bounded>=1.,1.,.5*(jnp.cos(jnp.pi*distance**(1./n))+1.))
    capped=(swe+new)>=1e8*denominator
    inverse=jnp.where(capped,1e8,(swe+new)/jnp.where(capped,1.,denominator))
    history=jnp.where(new>0.,inverse,history)+new
    valid=(jnp.isfinite(swe)&(swe>=0.)&jnp.isfinite(melt)&(melt>=0.)
        &jnp.isfinite(new)&(new>=0.)&jnp.isfinite(density)&(density>0.)
        &jnp.isfinite(albedo)&(albedo>=0.)&(albedo<=1.)
        &jnp.isfinite(old_flux)&(old_flux>=0.)&(old_flux<=1.)
        &jnp.isfinite(state.depth)&(state.depth>=0.)
        &jnp.isfinite(state.integrated_snow)&(state.integrated_snow>=0.)
        &jnp.isfinite(a)&(a>0.)&jnp.isfinite(n)&(n>0.)&jnp.isfinite(maximum)&(maximum>0.)
        &(~use_melt|melt_valid)&jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.)
        &jnp.isfinite(depth)&(depth>=0.)&jnp.isfinite(history)&(history>=0.)
        &((swe+new==0.)|(flux>0.)|(jnp.asarray(allow_unresolved)&(new==0.))))
    return SnowCoverUpdate(SnowCoverState(fraction,flux,depth,history),valid)
