"""Native PromoteOrDemote allocation and capacity-checked cohort splitting."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .cohorts import _capacity_check,cohort_inventory_valid
from ..biogeochem.turnover import active_pools,carbon_total

AREA_PRECISION=1e-9
HEIGHT_TOLERANCE=1e-3


class CanopyAllocation(NamedTuple):
    area: object  # input cohort slots, m2 to move
    available: object
    requested: object  # min(target,available), as in native promdem_area
    residual: object
    whole: object
    partial: object
    valid: object


def _ordered_sum(values):
    return jax.lax.scan(lambda total,value:(total+value,None),jnp.zeros((),values.dtype),values)[0]


def canopy_transfer_areas(area,height,active,target_area,competition_exponent,*,phase):
    """Native stochastic saturation redistribution or rank-ordered height groups.

    Inputs retain tallest-to-shortest list order. phase=1 demotes shortest
    first, phase=2 promotes tallest first. Rank groups compare every member
    with the first member, not its adjacent neighbor. Source tolerances and
    strict/inclusive comparisons are retained.
    """
    if phase not in (1,2):raise ValueError('phase must be native demotion=1 or promotion=2')
    area=jnp.asarray(area,dtype=jnp.result_type(area,1.));height=jnp.asarray(height);active=jnp.asarray(active,bool)
    target_area=jnp.asarray(target_area,dtype=area.dtype)
    competition_exponent=jnp.asarray(competition_exponent,dtype=area.dtype)
    if area.ndim!=1 or height.shape!=area.shape or active.shape!=area.shape:
        raise ValueError('matching one-dimensional cohort arrays required')
    capacity=area.size
    order=jnp.arange(capacity-1,-1,-1) if phase==1 else jnp.arange(capacity)
    m=active[order];h=jnp.where(m,height[order],1.);a=jnp.where(m,area[order],0.)
    # Native scratch list contains only selected cohorts, in directional order.
    gather=jnp.argsort(~m,stable=True);a=a[gather];h=h[gather];m=m[gather]
    total=_ordered_sum(a);request=jnp.minimum(target_area,total)
    run=target_area>=1e-30
    exponent=competition_exponent
    def stochastic(_):
        def allocate(_):
            weights=a/h**exponent if phase==1 else a*h**exponent
            summed=_ordered_sum(weights)
            attempts=request*weights/jnp.where(summed!=0.,summed,1.)
            excess=_ordered_sum(jnp.where(attempts>a,attempts-a,0.))
            remainder=_ordered_sum(jnp.where(attempts>a,0.,a-attempts))
            first=jnp.minimum(a,attempts)
            redistributed=first+jnp.where((excess>1e-30)&(jnp.abs(first-a)>1e-30),
                excess/jnp.where(remainder>0.,remainder,1.)*(a-first),0.)
            good=(summed>0.)&((excess<=1e-30)|(remainder>0.))
            return redistributed,good
        # Native trivial transfer bypasses all height powers and normalization.
        return jax.lax.cond(target_area>=total,lambda _:(a,jnp.array(True)),allocate,None)
    def rank_ordered(_):
        indices=jnp.arange(capacity,dtype=jnp.int32);count=jnp.sum(m,dtype=jnp.int32)
        def group(carry,_):
            output,start,moved,good=carry
            enabled=(start<count)&((request-moved)>AREA_PRECISION)
            safe=jnp.minimum(start,capacity-1)
            # Source scans contiguous selected cohorts with tolerance to the
            # first height of this group; this is deliberately non-transitive.
            different=(indices>start)&m&(jnp.abs(h-h[safe])>HEIGHT_TOLERANCE)
            stop=jnp.minimum(jnp.min(jnp.where(different,indices,capacity)),count)
            members=(indices>=start)&(indices<stop)&enabled
            group_area=_ordered_sum(jnp.where(members,a,0.))
            remainder=jnp.minimum(request-moved,group_area)
            donations=jnp.where(members,remainder*a/jnp.where(group_area>0.,group_area,1.),0.)
            output=output+donations
            # Preserve the native sequential additions of each group member.
            moved=jax.lax.scan(lambda x,y:(x+y,None),moved,donations)[0]
            return (output,jnp.where(enabled,stop,count),moved,good&(~enabled|(group_area>0.))),None
        (output,_,_,good),_=jax.lax.scan(group,(jnp.zeros_like(a),jnp.array(0,jnp.int32),jnp.zeros((),a.dtype),jnp.array(True)),None,length=capacity)
        return output,good
    values,good=jax.lax.cond(run,lambda _:jax.lax.cond(competition_exponent>=0.,stochastic,rank_ordered,None),
        lambda _:(jnp.zeros_like(a),jnp.array(True)),None)
    values=jnp.where(run&m,values,0.)
    # Undo compact scratch ordering and directional traversal.
    output=jnp.zeros_like(area).at[order[gather]].set(values)
    selected=active&run
    whole=selected&(jnp.abs(output-area)<AREA_PRECISION)
    partial=selected&~whole&(output>0.)
    residual=_ordered_sum(values)-jnp.where(run,request,0.)
    valid=(jnp.isfinite(target_area)&(target_area>=0.)&jnp.isfinite(competition_exponent)
        &jnp.all(jnp.where(active,jnp.isfinite(area)&(area>=0.)&jnp.isfinite(height)&(height>0.),True))
        &jnp.all(jnp.isfinite(values)&(values>=0.)&((values-a)<=AREA_PRECISION))
        &(~run|good)&jnp.isfinite(residual)&(jnp.abs(residual)<=AREA_PRECISION+1e-12*jnp.maximum(total,1.)))
    return CanopyAllocation(output,total,jnp.where(run,request,0.),residual,whole,partial,valid)


class CanopyTransfer(NamedTuple):
    inventory: object
    source_index: object
    is_copy: object
    crown_area: object  # native total area at output count, m2
    area_updated: object  # source recomputes c_area only in the targeted layer
    allocation: CanopyAllocation
    moved_number: object  # input slots, native original's post-split n when pd_area>0
    moved_carbon: object  # native diagnostic excludes reproduction, kgC/patch
    overflow: object
    carbon_residual: object
    number_residual: object
    valid: object


def transfer_cohorts(initial,individual_crown_area,target_layer,target_area,competition_exponent,
        *,phase,pft_capacity,extra_update=None):
    """Copy per-individual state; copy stays in layer, original moves +/-1.

    individual_crown_area is actual forward carea_allom per plant at the
    current spread. Extra host fields require extra_update(proposal,source,
    is_copy,crown_area,area_updated) returning FusionExtra(memory,valid).
    This allows explicit c_area refresh while preserving all other copied
    memories. Overflow or invalid allocation/host memory restores every field.
    No cohort truncation is accepted. Patch layer iteration/termination/fusion
    must be performed by the enclosing native canopy algorithm.
    """
    capacity=_capacity_check(initial)
    if initial.memory.extra is not None and extra_update is None:
        raise ValueError('explicit extra memory update required for canopy transfer')
    m=initial.active
    per=jnp.where(m,jnp.asarray(individual_crown_area),0.)
    if per.shape!=m.shape:raise ValueError('per-individual crown area must preserve cohort capacity')
    total=per*jnp.where(m,initial.number,0.)
    selected=m&(initial.canopy_layer==target_layer)
    allocation=canopy_transfer_areas(total,initial.height,selected,target_area,competition_exponent,phase=phase)
    split=allocation.partial;whole=allocation.whole
    # Source clips only the retained copy's ratio, then subtracts its count
    # from the original. Preserve that arithmetic rather than n*donation/area.
    fraction=jnp.minimum(1.,jnp.maximum(0.,(total-allocation.area)/jnp.where(total>0.,total,1.)))
    copied=jnp.where(split,initial.number*fraction,0.)
    original=initial._replace(number=jnp.where(split,initial.number-copied,initial.number),
        canopy_layer=initial.canopy_layer+jnp.where(whole|split,1 if phase==1 else -1,0))
    copy=initial._replace(number=copied,active=split)
    combined=jax.tree.map(lambda a,b:jnp.concatenate((a,b),axis=0),original,copy)
    index=jnp.arange(capacity)
    # Copy is inserted immediately above its original, including equal heights.
    keys=jnp.concatenate((2*index+1,2*index))
    order=jnp.argsort(jnp.where(combined.active,keys,2*capacity),stable=True)[:capacity]
    proposal=jax.tree.map(lambda x:x[order],combined)
    source=order%capacity;is_copy=(order>=capacity)&proposal.active
    area=per[source]*jnp.where(proposal.active,proposal.number,0.)
    updated=proposal.active&selected[source]&(target_area>=1e-30)
    good=jnp.array(True)
    if initial.memory.extra is not None:
        receipt=extra_update(proposal,source,is_copy,area,updated)
        proposal=proposal._replace(memory=proposal.memory._replace(extra=receipt.memory))
        good=receipt.valid
    overflow=jnp.sum(m)+jnp.sum(split)>capacity
    def carbon(s):return jnp.sum(carbon_total(active_pools(s.plants.carbon,s.active))*jnp.where(s.active,s.number,0.))
    number=lambda s:jnp.sum(jnp.where(s.active,s.number,0.))
    cres=carbon(proposal)-carbon(initial);nres=number(proposal)-number(initial)
    valid=(allocation.valid&~overflow&good&cohort_inventory_valid(initial,pft_capacity,allow_zero_number=True)
        &cohort_inventory_valid(proposal,pft_capacity,allow_zero_number=True)&jnp.all(jnp.where(m,jnp.isfinite(per)&(per>0.),True))
        &jnp.isfinite(target_layer)&(target_layer>=1)&(target_layer==jnp.floor(target_layer))
        &jnp.isfinite(cres)&(jnp.abs(cres)<1e-10*jnp.maximum(1.,jnp.abs(carbon(initial))))
        &jnp.isfinite(nres)&(jnp.abs(nres)<1e-12*jnp.maximum(1.,jnp.abs(number(initial)))))
    moved=jnp.where(selected&(allocation.area>0.),original.number,0.)
    p=active_pools(initial.plants.carbon,m)
    diagnostic=carbon_total(p)-p.reproduction
    accepted=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposal,initial)
    return CanopyTransfer(accepted,jnp.where(valid&proposal.active,source,-1),valid&is_copy,
        jnp.where(valid&proposal.active,area,0.),valid&updated,allocation,jnp.where(valid,moved,0.),
        jnp.where(valid,jnp.sum(diagnostic*moved),0.),overflow,cres,nres,valid)
