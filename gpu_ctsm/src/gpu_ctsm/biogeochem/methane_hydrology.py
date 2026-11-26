"""Native methane water-table index and selected inundation diagnoses."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class MethaneWaterTable(NamedTuple):
    layer: jax.Array  # one-based layer above water table, 0 means surface
    perch: jax.Array
    valid: jax.Array


def methane_water_table(temperature,water_volume,porosity,saturation_threshold):
    """get_jwt: strict water/frozen comparisons and bottom-up first crossing.

    This is the methane-specific layer index, not the continuous hydrologic
    water-table depth. Fully saturated frozen layers truncate the search
    above the shallowest such layer. Equality at freezing is permeable.
    """
    t,w,phi=jnp.broadcast_arrays(*(jnp.asarray(x) for x in (temperature,water_volume,porosity)))
    if t.ndim<1 or t.shape[-1]<1:raise ValueError('physical soil layer axis required')
    n=t.shape[-1];threshold=jnp.asarray(saturation_threshold)[...,None]*phi
    frozen=(t<273.15)&(w>threshold)
    perch=jnp.min(jnp.where(frozen,jnp.arange(n),n),axis=-1)
    crossing=(w[...,1:]>threshold[...,1:])&(w[...,:-1]<threshold[...,:-1])
    eligible=(jnp.arange(2,n+1)<=perch[...,None])&crossing
    # Descending source scan exits at the deepest eligible crossing.
    deepest=jnp.max(jnp.where(eligible,jnp.arange(1,n),0),axis=-1,initial=0)
    layer=jnp.where(deepest>0,deepest,perch)
    layer=jnp.where((layer==perch)&(w[...,0]>threshold[...,0]),0,layer)
    valid=jnp.all(jnp.isfinite(t)&(t>0.)&jnp.isfinite(w)&(w>=0.)&jnp.isfinite(phi)&(phi>0.)&(phi<=1.),axis=-1)
    valid=valid&jnp.isfinite(saturation_threshold)&(jnp.asarray(saturation_threshold)>=0.)&(jnp.asarray(saturation_threshold)<=1.)
    return MethaneWaterTable(layer,perch,valid)


class InundationDiagnosis(NamedTuple):
    fraction: jax.Array
    unclipped: jax.Array
    valid: jax.Array


def tws_inundation(total_water_storage,slope,intercept):
    """Pinned TWS_inversion CalcFinundated, after stream spatial mapping.

    TWS is kg/m2, gridcell total water storage; not just soil liquid water.
    slope/intercept come from FWS_TWS_A/B streams, not fitted substitutes.
    """
    tws,a,b=jnp.broadcast_arrays(*(jnp.asarray(x) for x in (total_water_storage,slope,intercept)))
    raw=a*tws+b
    valid=jnp.isfinite(tws)&jnp.isfinite(a)&jnp.isfinite(b)&jnp.isfinite(raw)
    return InundationDiagnosis(jnp.minimum(1.,jnp.maximum(0.,raw)),raw,valid)
