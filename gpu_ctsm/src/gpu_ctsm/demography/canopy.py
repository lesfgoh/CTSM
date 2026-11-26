"""Atomic single-patch native canopy balance loop and demographic consumers."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .cohorts import _capacity_check
from .canopy_transfer import transfer_cohorts,_ordered_sum
from .fusion import fuse_cohorts,FusionExtra
from .termination import terminate_cohorts
from ..biogeochem.turnover import active_pools,carbon_total
from ..biogeochem.litter import litter_total


class CanopyMemory(NamedTuple):
    crown_area: object  # source c_area, m2/patch; includes n exactly once
    yesterday_layer: object  # unconditional number-weighted on source fusion


class CanopyOrganization(NamedTuple):
    inventory: object
    litter: object
    memory: CanopyMemory
    layers: object
    zstar: object
    iterations: object
    demotion_rate: object  # individuals/patch by source size class
    promotion_rate: object
    demotion_carbon: object  # kgC/patch, source movement diagnostic excludes repro
    promotion_carbon: object
    terminated_number: object  # cstarv, canopy-level, number-density
    fusions: object
    transfers: object
    exhausted: object
    layer_overflow: object
    cohort_overflow: object
    fusion_exhausted: object
    carbon_residual: object  # plants/patch area + fragmenting litter
    valid: object


class _State(NamedTuple):
    inventory: object
    litter: object
    valid: object
    demotion: object
    promotion: object
    demotion_carbon: object
    promotion_carbon: object
    terminated: object
    fusions: object
    transfers: object
    layer_overflow: object
    cohort_overflow: object
    fusion_exhausted: object


def organize_canopy(initial,litter,patch_area,crown_geometry,fusion_geometry,litter_mapping,
        *,competition_exponent,size_tolerance,age_tolerance,max_cohorts,nclmax,pft_capacity,
        age_tracking=True,max_fusion_passes=256,max_layers=None,max_balance_passes=None,
        size_class=None,size_classes=1,initial_zstar=0.,extra_area_update=None,
        extra_transfer=None,extra_fusion=None,extra_begin=None,initial_memory=None):
    """Source canopy_structure for one patch, including all termination levels.

    crown_geometry(host_inventory) returns per-individual area and valid fields
    (e.g. AllometricValue). fusion_geometry is the normal native fusion callback.
    litter_mapping supplies roots/tissue traits for each exact current topology.
    Additional host memory requires area/transfer/fusion callbacks returning
    FusionExtra; extra_begin(host,yesterday) can initialize duplicated history.
    Core native crown area and yesterday's layer are carried automatically,
    including through copies, fusion and termination, and returned as memory.

    Fixed layer/pass bounds reject rather than truncate. The default balance
    bound preserves source counter>nclmax+7, allowing nclmax+8 attempts. A lower
    explicit resource bound can reject sooner; it never accepts an unbalanced
    result. Every late failure restores the original inventory and litter.
    Patch dynamics and site-wide spread are separate source steps.
    """
    capacity=_capacity_check(initial)
    if any(jnp.ndim(x)!=0 for x in (patch_area,competition_exponent,initial_zstar)):
        raise ValueError('pointwise patch area, competition exponent and zstar required')
    if not isinstance(nclmax,int) or nclmax<1:raise ValueError('positive static nclmax required')
    if not isinstance(size_classes,int) or size_classes<1:raise ValueError('positive static size class capacity required')
    source_passes=nclmax+8
    passes=source_passes if max_balance_passes is None else min(max_balance_passes,source_passes)
    layers=nclmax+source_passes+1 if max_layers is None else max_layers
    if not isinstance(passes,int) or passes<1 or not isinstance(layers,int) or layers<1:
        raise ValueError('positive static balance/layer bounds required')
    has_extra=initial.memory.extra is not None
    if has_extra and any(x is None for x in (extra_area_update,extra_transfer,extra_fusion)):
        raise ValueError('explicit area, transfer and fusion rules required for host canopy memories')
    dtype=initial.number.dtype;zero=jnp.zeros((),dtype);izero=jnp.zeros((),jnp.int32)
    empty_memory=CanopyMemory(jnp.zeros(capacity,dtype),jnp.zeros(capacity,dtype))
    rollback_memory=empty_memory if initial_memory is None else initial_memory
    if any(jnp.shape(x)!=(capacity,) for x in rollback_memory):
        raise ValueError('initial canopy memory must preserve cohort capacity')
    working=initial._replace(memory=initial.memory._replace(extra={'host':initial.memory.extra,'canopy':rollback_memory}))
    def host(s):return s._replace(memory=s.memory._replace(extra=s.memory.extra['host']))
    def set_host(s,extra):return s._replace(memory=s.memory._replace(extra={**s.memory.extra,'host':extra}))
    def set_memory(s,memory):return s._replace(memory=s.memory._replace(extra={**s.memory.extra,'canopy':memory}))
    def layer_count(s):return jnp.maximum(1,jnp.max(jnp.where(s.active,s.canopy_layer,0))).astype(jnp.int32)
    def terminate(state,level):
        roots,tissue=litter_mapping(host(state.inventory))
        receipt=terminate_cohorts(state.inventory,state.litter,roots,tissue,patch_area,
            level=level,nclmax=nclmax,pft_capacity=pft_capacity)
        counts=jnp.stack([_ordered_sum(jnp.where(receipt.decision.kind==k,receipt.removed_number,0.)) for k in (1,2,3)])
        return state._replace(inventory=receipt.inventory,litter=receipt.litter,
            valid=state.valid&receipt.valid,terminated=state.terminated+counts)
    def wrapped_geometry(a,b,p):return fusion_geometry(host(a),host(b),host(p))
    def wrapped_fusion(a,b,p,g):
        n=a.number+b.number
        yesterday=(a.number*a.memory.extra['canopy'].yesterday_layer+b.number*b.memory.extra['canopy'].yesterday_layer)/n
        memory=CanopyMemory(g.crown_area,yesterday)
        extra=None;good=jnp.array(True)
        if has_extra:
            r=extra_fusion(host(a),host(b),host(p),g)
            extra=r.memory;good=r.valid
        return FusionExtra({'host':extra,'canopy':memory},good)
    def fuse(state):
        r=fuse_cohorts(state.inventory,wrapped_geometry,size_tolerance=size_tolerance,
            age_tolerance=age_tolerance,max_cohorts=max_cohorts,pft_capacity=pft_capacity,
            age_tracking=age_tracking,max_passes=max_fusion_passes,extra_fusion=wrapped_fusion)
        return state._replace(inventory=r.inventory,valid=state.valid&r.valid,fusions=state.fusions+r.fusions,
            fusion_exhausted=state.fusion_exhausted|r.exhausted)
    def query(state,layer):
        s=state.inventory;geometry=crown_geometry(host(s))
        per=jnp.where(s.active,geometry.value,0.)
        area=per*jnp.where(s.active,s.number,0.)
        good=jnp.all(jnp.where(s.active,geometry.valid,True))&jnp.all(jnp.isfinite(area)&(area>=0.))
        s=set_memory(s,s.memory.extra['canopy']._replace(crown_area=area))
        if has_extra:
            r=extra_area_update(host(s),area)
            s=set_host(s,r.memory);good=good&r.valid
        total=_ordered_sum(jnp.where(s.active&(s.canopy_layer==layer),area,0.))
        return state._replace(inventory=s,valid=state.valid&good),per,total
    def wrapped_transfer(s,source,is_copy,area,updated):
        memory=s.memory.extra['canopy']
        memory=memory._replace(crown_area=jnp.where(updated,area,memory.crown_area))
        extra=None;good=jnp.array(True)
        if has_extra:
            r=extra_transfer(host(s),source,is_copy,area,updated)
            extra=r.memory;good=r.valid
        return FusionExtra({'host':extra,'canopy':memory},good)
    def transfer(state,layer,phase):
        before=state.inventory
        state,per,area=query(state,layer if phase==1 else layer-1)
        target=jnp.maximum(0.,area-patch_area if phase==1 else patch_area-area)
        receipt=transfer_cohorts(state.inventory,per,layer,target,competition_exponent,
            phase=phase,pft_capacity=pft_capacity,extra_update=wrapped_transfer)
        classes=jnp.zeros(capacity,jnp.int32) if size_class is None else jnp.asarray(size_class(host(before)))
        if classes.shape!=(capacity,) or not jnp.issubdtype(classes.dtype,jnp.integer):
            raise ValueError('integer source size-class index per cohort required')
        m=receipt.moved_number>0.
        good=jnp.all(jnp.where(m,(classes>=0)&(classes<size_classes),True))
        order=jnp.arange(capacity-1,-1,-1) if phase==1 else jnp.arange(capacity)
        p=active_pools(before.plants.carbon,before.active)
        diagnostic=carbon_total(p)-p.reproduction
        def accumulate(carry,i):
            rate,carbon=carry
            at=jnp.clip(classes[i],0,size_classes-1)
            return (rate.at[at].add(receipt.moved_number[i]),carbon+diagnostic[i]*receipt.moved_number[i]),None
        rate=state.demotion if phase==1 else state.promotion
        carbon=state.demotion_carbon if phase==1 else state.promotion_carbon
        (rate,carbon),_=jax.lax.scan(accumulate,(rate,carbon),order)
        result=state._replace(inventory=receipt.inventory,valid=state.valid&receipt.valid&good,
            transfers=state.transfers+jnp.sum(receipt.allocation.partial,dtype=jnp.int32),
            cohort_overflow=state.cohort_overflow|receipt.overflow)
        return result._replace(demotion=rate,demotion_carbon=carbon) if phase==1 else result._replace(promotion=rate,promotion_carbon=carbon)
    def phase_loop(state,phase):
        z=layer_count(state.inventory)
        over=z>layers
        state=state._replace(valid=state.valid&~over,layer_overflow=state.layer_overflow|over)
        def layer_step(state,layer):
            enabled=state.valid&(layer<=z)&((layer>=2) if phase==2 else True)
            return jax.lax.cond(enabled,lambda s:transfer(s,layer,phase),lambda s:s,state),None
        state,_=jax.lax.scan(layer_step,state,jnp.arange(1,layers+1,dtype=jnp.int32))
        return state,z
    def check_balance(state):
        z=layer_count(state.inventory)
        def check(carry,layer):
            state,unbalanced=carry
            def evaluate(carry):
                state,unbalanced=carry
                state,_,area=query(state,layer)
                difference=area-patch_area
                bad=jnp.where(layer<z,jnp.abs(difference)>1e-7,difference>1e-7)
                return state,unbalanced|bad
            return jax.lax.cond(state.valid&(layer<=z),evaluate,lambda c:c,(state,unbalanced)),None
        (state,unbalanced),_=jax.lax.scan(check,(state,jnp.array(False)),jnp.arange(1,nclmax+1,dtype=jnp.int32))
        return state,unbalanced
    valid=jnp.isfinite(patch_area)&(patch_area>0.)&jnp.isfinite(competition_exponent)&jnp.isfinite(initial_zstar)
    state=_State(working,litter,valid,jnp.zeros(size_classes,dtype),jnp.zeros(size_classes,dtype),
        zero,zero,jnp.zeros(3,dtype),izero,izero,jnp.array(False),jnp.array(False),jnp.array(False))
    state=terminate(terminate(state,1),2)
    s=state.inventory
    yesterday=jnp.where(s.active,s.canopy_layer,0.).astype(dtype)
    s=set_memory(s,s.memory.extra['canopy']._replace(yesterday_layer=yesterday))
    if has_extra and extra_begin is not None:
        receipt=extra_begin(host(s),yesterday)
        s=set_host(s,receipt.memory);state=state._replace(valid=state.valid&receipt.valid)
    state=state._replace(inventory=s)
    def balance_step(carry,_):
        state,more,count=carry
        def attempt(state):
            state,_=phase_loop(state,1)
            state=fuse(terminate(state,1))
            z=layer_count(state.inventory)
            def promote(state):
                state,_=phase_loop(state,2)
                return fuse(terminate(state,1))
            state=jax.lax.cond(state.valid&(z>1),promote,lambda s:s,state)
            return check_balance(state)
        enabled=state.valid&more
        state,need=jax.lax.cond(enabled,attempt,lambda s:(s,more),state)
        return (state,need,count+enabled.astype(jnp.int32)),None
    (state,more,count),_=jax.lax.scan(balance_step,(state,jnp.array(True),izero),None,length=passes)
    exhausted=state.valid&more
    state=state._replace(valid=state.valid&~more)
    state=terminate(state,3)
    s=state.inventory;z=layer_count(s)
    def boundary(carry,row):
        previous_layer,previous_height,zstar=carry
        active,layer,height=row
        value=jnp.where(active&(layer==2)&(previous_layer==1),previous_height,zstar)
        return (jnp.where(active,layer,previous_layer),jnp.where(active,height,previous_height),value),None
    (_,_,zstar),_=jax.lax.scan(boundary,(jnp.array(0,s.canopy_layer.dtype),zero,zero),
        (s.active,s.canopy_layer,s.height))
    zstar=jnp.where(competition_exponent<0.,zstar,initial_zstar)
    def plant(s):return jnp.sum(carbon_total(active_pools(s.plants.carbon,s.active))*jnp.where(s.active,s.number,0.))
    residual=(plant(s)-plant(initial))/jnp.where(patch_area>0.,patch_area,1.)+litter_total(state.litter)-litter_total(litter)
    valid=state.valid&(z<=nclmax)&jnp.isfinite(residual)&(jnp.abs(residual)<1e-10)
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),host(s),initial)
    selected_litter=jax.tree.map(lambda a,b:jnp.where(valid,a,b),state.litter,litter)
    memory=jax.tree.map(lambda a,b:jnp.where(valid,a,b),s.memory.extra['canopy'],rollback_memory)
    return CanopyOrganization(selected,selected_litter,memory,jnp.where(valid,z,layer_count(initial)),
        jnp.where(valid,zstar,initial_zstar),count,jnp.where(valid,state.demotion,0.),jnp.where(valid,state.promotion,0.),
        jnp.where(valid,state.demotion_carbon,0.),jnp.where(valid,state.promotion_carbon,0.),
        jnp.where(valid,state.terminated,0.),jnp.where(valid,state.fusions,0),jnp.where(valid,state.transfers,0),
        exhausted,state.layer_overflow,state.cohort_overflow,state.fusion_exhausted,residual,valid)
