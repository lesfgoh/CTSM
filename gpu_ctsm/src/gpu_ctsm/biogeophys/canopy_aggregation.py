"""Source leaf_area_profile accumulation, with explicit cohort/PFT mapping.

Profiles end in (stratum, PFT, leaf); source indices become zero based here.
This is a fixed-topology operation, not canopy competition or promotion.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class AggregatedCanopy(NamedTuple):
    total_lai: jax.Array
    total_sai: jax.Array
    exposed_lai: jax.Array
    exposed_sai: jax.Array
    canopy_area: jax.Array
    count: jax.Array
    stratum_lai: jax.Array  # per total vegetated canopy area, before normalization
    valid: jax.Array


def aggregate_canopy_layers(layers, crown_fraction, canopy_index, pft_index,
                           vegetated_fraction, *, strata, pfts, active=True):
    """Accumulate cohort profiles and normalize each occupied radiative bin.

    ``crown_fraction`` is cohort footprint per patch area. The denominator is
    the total vegetated footprint (top stratum), shared by all strata. Counts
    are the maximum cohort NV in each bin, including buried layers. Inactive
    cohorts may contain NaNs and -1 IDs. Active bad indices fail validity.
    Static capacities must be positive. Leading batch axes broadcast.
    """
    if strata < 1 or pfts < 1:
        raise ValueError('strata and pfts must be positive static capacities')
    ci, pi, m = jnp.broadcast_arrays(jnp.asarray(canopy_index),
                                    jnp.asarray(pft_index),jnp.asarray(active,bool))
    if ci.ndim < 1 or not (jnp.issubdtype(ci.dtype,jnp.integer) and
                          jnp.issubdtype(pi.dtype,jnp.integer)):
        raise ValueError('indices must be integer arrays ending in cohort')
    values=[jnp.asarray(x) for x in layers[:4]]
    if values[0].ndim < 2 or min(values[0].shape[-2:]) == 0:
        raise ValueError('profiles require nonempty cohort and leaf axes')
    n,nl=values[0].shape[-2:]
    batch=jnp.broadcast_shapes(*(x.shape[:-2] for x in values),ci.shape[:-1],
        jnp.shape(crown_fraction)[:-1],jnp.shape(layers.count)[:-1],jnp.shape(vegetated_fraction))
    ci,pi,m=[jnp.broadcast_to(x,batch+(n,)) for x in (ci,pi,m)]
    count=jnp.broadcast_to(layers.count,batch+(n,))
    crown=jnp.where(m,jnp.broadcast_to(crown_fraction,batch+(n,)),0.)
    cover=jnp.broadcast_to(vegetated_fraction,batch)
    ids_ok=(ci>=0)&(ci<strata)&(pi>=0)&(pi<pfts)
    counted=m[...,None]&(jnp.arange(nl)<count[...,None])
    membership=jax.nn.one_hot(jnp.where(m&ids_ok,ci*pfts+pi,-1),strata*pfts)
    weight=jnp.where((cover>1e-30)[...,None],crown/jnp.where(cover>1e-30,cover,1.)[...,None],0.)
    def accumulate(x):
        return jnp.einsum('...cg,...cl->...gl',membership,x).reshape(batch+(strata,pfts,nl))
    area=accumulate(jnp.where(counted,weight[...,None],0.))
    totals=[accumulate(jnp.where(counted,x,0.)*weight[...,None]) for x in values]
    profiles=[x/jnp.where(area>1e-30,area,1.) for x in totals]
    counts=jnp.max(jnp.where(membership>0.,jnp.where(m,count,0)[...,None],0),axis=-2)
    counts=counts.reshape(batch+(strata,pfts))
    finite=jnp.ones(batch+(n,),bool)
    for x in values:
        finite=finite&jnp.all(~counted|(jnp.isfinite(x)&(x>=0.)),axis=-1)
    finite=finite&jnp.all(~counted|((values[2]<=values[0]+1e-12)&(values[3]<=values[1]+1e-12)),axis=-1)
    valid=(jnp.all(~m|(ids_ok&jnp.isfinite(crown)&(crown>0.)&finite&layers.valid
            &(count>=0)&(count<=nl)),axis=-1)
        &jnp.isfinite(cover)&(cover>=0.)&(cover<=1.)
        &jnp.all(jnp.sum(area,axis=-2)<=1.+1e-10,axis=(-2,-1))
        &(jnp.abs(jnp.sum(jnp.where(m&(ci==0),crown,0.),axis=-1)-cover)<=1e-10))
    return AggregatedCanopy(*profiles,area,counts,jnp.sum(totals[0],axis=(-2,-1)),valid)


def first_rate_owners(pft_index, active_layers):
    """Source rate-mask owner, per cohort/leaf in tallest-to-shortest order.

    Used only for the selected carbon-only, single-leaf-age, nonhydraulic
    Norman branch. With multiple leaf ages source recomputes each cohort.
    """
    pi=jnp.asarray(pft_index)
    m=jnp.asarray(active_layers,bool)
    n=m.shape[-2]
    candidates=(pi[..., :,None]==pi[...,None,:])[...,None]&m[...,None,:,:]
    owners=jnp.min(jnp.where(candidates,jnp.arange(n)[...,None],n),axis=-2)
    return jnp.minimum(owners,n-1)
