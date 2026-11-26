"""Site canopy spread step from native EDCanopyStructureMod."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class CanopySpread(NamedTuple):
    spread: object
    top_woody_area: object
    closure: object
    valid: object


def canopy_spread(initial,cohort_crown_area,woody,canopy_layer,active,site_area,closure_threshold):
    """Native +/-0.05 from current woody top-layer area, then [0,1] bounds.

    cohort_crown_area is forward carea_allom evaluated at the OLD spread and
    includes cohort count exactly once. Sum all patches' absolute areas before
    dividing by the common site area. Threshold equality increases spread.
    Retain old-spread area receipts; recomputation belongs to the next consumer.
    """
    m=jnp.asarray(active,bool);area=jnp.where(m,cohort_crown_area,0.)
    if jnp.shape(area)!=jnp.shape(m) or jnp.shape(woody)!=m.shape or jnp.shape(canopy_layer)!=m.shape:
        raise ValueError('matching patch/cohort crown area, woody, layer and active axes required')
    values=jnp.ravel(jnp.where(m&jnp.asarray(woody,bool)&(canopy_layer==1),area,0.))
    total=jax.lax.scan(lambda x,y:(x+y,None),jnp.zeros((),values.dtype),values)[0]
    closure=total/jnp.where(site_area>0.,site_area,1.)
    proposal=jnp.maximum(jnp.minimum(initial+jnp.where(closure>closure_threshold,-.05,.05),1.),0.)
    valid=(jnp.isfinite(initial)&(initial>=0.)&(initial<=1.)&jnp.isfinite(site_area)&(site_area>0.)
        &jnp.isfinite(closure_threshold)&(closure_threshold>=0.)&jnp.all(jnp.isfinite(area)&(area>=0.))
        &jnp.all(jnp.where(m,(canopy_layer>=1)&(canopy_layer==jnp.floor(canopy_layer)),True)))
    return CanopySpread(jnp.where(valid,proposal,initial),total,closure,valid)
