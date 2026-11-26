"""Source carbon12 deciduous drop and storage flush; decisions stay explicit."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .turnover import active_pools,pools_valid,carbon_total
from ..state.carbon import CohortCarbonPools


class PhenologyEvent(NamedTuple):
    action: str  # static 'drop' or 'flush'
    organ: str  # static leaf/fine_root/sapwood/structural
    fraction: jax.Array
    enabled: jax.Array = True  # per-cohort source call gate, separate from cohort activity


class PhenologyInputs(NamedTuple):
    events: tuple  # ordered source operations; close over string choices in JIT
    woody: jax.Array = True


class PhenologyUpdate(NamedTuple):
    pools: CohortCarbonPools
    litter: CohortCarbonPools
    net_allocation: CohortCarbonPools  # signed internal transfer, sums to zero
    transferred: jax.Array  # kgC/individual from storage, not external input
    residual: jax.Array
    valid: jax.Array


def phenology_transfer(pools,fraction,*,organ,action,woody=True,active=True):
    """PRTPhenologyFlush / DeciduousTurnoverSimpleRetranslocation, C12.

    Carbon drop has zero retranslocation. Flushing transfers a fraction of
    CURRENT storage to the youngest leaf bin or the selected scalar organ.
    Leaf/root operations support woody plants; stem operations require grass.
    No capacity limitation, clamping or inferred event schedule is added.
    Hypotheses with one storage pool (source 1/2) are the supported layout.
    """
    if organ not in ('leaf','fine_root','sapwood','structural'):raise ValueError('unsupported phenology organ')
    if action not in ('drop','flush'):raise ValueError('phenology action must be drop or flush')
    if jnp.ndim(pools.leaf)<1 or pools.leaf.shape[-1]<1:raise ValueError('physical leaf-age axis required')
    batch=jnp.broadcast_shapes(pools.leaf.shape[:-1],*(jnp.shape(x) for x in pools[1:]),
        jnp.shape(fraction),jnp.shape(woody),jnp.shape(active))
    p=CohortCarbonPools(jnp.broadcast_to(pools.leaf,batch+pools.leaf.shape[-1:]),
        *(jnp.broadcast_to(x,batch) for x in pools[1:]))
    m=jnp.broadcast_to(jnp.asarray(active,bool),batch);p=active_pools(p,m)
    f=jnp.where(m,jnp.broadcast_to(fraction,batch),0.)
    zero=jax.tree.map(jnp.zeros_like,p)
    litter=zero;net=zero;transferred=jnp.zeros(batch,dtype=jnp.result_type(p.storage,1.))
    original=getattr(p,organ)
    if action=='drop':
        removed=original*(f[...,None] if organ=='leaf' else f)
        new=p._replace(**{organ:original-removed})
        litter=zero._replace(**{organ:removed})
    else:
        transferred=p.storage*f
        addition=(jax.nn.one_hot(0,p.leaf.shape[-1])*transferred[...,None]
            if organ=='leaf' else transferred)
        new=p._replace(storage=p.storage-transferred,**{organ:original+addition})
        net=zero._replace(storage=-transferred,**{organ:addition})
    residual=carbon_total(new)+carbon_total(litter)-carbon_total(p)
    allowed=jnp.asarray(True) if organ in ('leaf','fine_root') else ~jnp.asarray(woody,bool)
    valid=(pools_valid(p)&pools_valid(new)&pools_valid(litter)&jnp.where(m,allowed,True)
        &jnp.isfinite(f)&(f>=0.)&(f<=1.)&jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return PhenologyUpdate(new,litter,net,transferred,residual,valid)


def apply_phenology(pools,inputs,*,active=True):
    """Compose prescribed decisions in order; earlier invalid steps stay invalid.

    Environmental phenology, cumulative memory, dates and satellite decisions
    must still supply these operations. This is pool/flux bookkeeping, not a
    substitute for that state machine. Fractions of storage are sequential,
    never all evaluated against one pre-event storage snapshot.
    """
    current=active_pools(pools,active);original=current
    litter=jax.tree.map(jnp.zeros_like,current);net=litter
    moved=jnp.zeros_like(current.storage);valid=pools_valid(current)
    for event in inputs.events:
        enabled=jnp.asarray(active,bool)&jnp.asarray(event.enabled,bool)
        result=phenology_transfer(current,event.fraction,organ=event.organ,action=event.action,
            woody=inputs.woody,active=enabled)
        # An uncalled operation holds physical pools; an inactive cohort is
        # padding sanitized above. These are distinct source conditions.
        current=CohortCarbonPools(jnp.where(enabled[...,None],result.pools.leaf,current.leaf),
            *(jnp.where(enabled,new,old) for new,old in zip(result.pools[1:],current[1:])))
        litter=jax.tree.map(jnp.add,litter,result.litter)
        net=jax.tree.map(jnp.add,net,result.net_allocation)
        moved=moved+result.transferred;valid=valid&result.valid
    residual=carbon_total(current)+carbon_total(litter)-carbon_total(original)
    valid=valid&jnp.isfinite(residual)&(jnp.abs(residual)<1e-10)
    return PhenologyUpdate(current,litter,net,moved,residual,valid)
