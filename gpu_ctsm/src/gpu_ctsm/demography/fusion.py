"""Bounded native cohort fusion with whole-inventory conservation gates."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .cohorts import _capacity_check,cohort_inventory_valid
from ..biogeochem.turnover import active_pools,carbon_total


class FusionExtra(NamedTuple):
    memory: object
    valid: object  # host validation of additional represented memories


class CohortFusion(NamedTuple):
    inventory: object
    source_index: object  # survivor -> original recipient slot, -1 when inactive/rejected
    fusions: object
    passes: object
    size_tolerance: object
    age_tolerance: object
    exhausted: object
    carbon_residual: object
    number_residual: object
    valid: object


def fusion_eligible(current,donor,size_tolerance,age_tolerance,*,distinct=True):
    """Native strict diameter / inclusive age predicates and class boundaries."""
    d1=current.plants.diameter;d2=donor.plants.diameter
    difference=jnp.abs((d1-d2)/(.5*(d1+d2)))
    a=current.age;b=donor.age
    age_difference=jnp.where(jnp.abs(a-b)<1e-30,0.,jnp.abs((a-b)/jnp.where(a+b!=0.,.5*(a+b),1.)))
    return (current.active&donor.active&distinct&(difference<size_tolerance)
        &(age_difference<=age_tolerance)&(current.pft==donor.pft)
        &(current.crown_damage==donor.crown_damage)&(current.canopy_layer==donor.canopy_layer)
        &(current.isnew==donor.isnew))


def _fuse_pair(current,donor,geometry,extra_fusion):
    n1=current.number;n2=donor.number;n=n1+n2;w=n1/n
    # PARTEH explicitly uses recipient weight and its complement, including
    # net_alloc; ordinary cohort diagnostics instead use (n1*x+n2*y)/newn.
    parteh=lambda a,b:w*a+(1.-w)*b
    mean=lambda a,b:(n1*a+n2*b)/n
    carbon=jax.tree.map(parteh,current.plants.carbon,donor.plants.carbon)
    net_allocation=jax.tree.map(parteh,current.memory.net_allocation,donor.memory.net_allocation)
    trim=mean(current.canopy_trim,donor.canopy_trim)
    proposed=current._replace(number=n,age=current.age*(n1/n)+donor.age*(n2/n),canopy_trim=trim,
        plants=current.plants._replace(carbon=carbon))
    shape=geometry(current,donor,proposed)
    proposed=proposed._replace(height=shape.height,plants=proposed.plants._replace(diameter=shape.diameter))
    hold=current.memory.respiration._replace(**{name:mean(getattr(current.memory.respiration,name),
        getattr(donor.memory.respiration,name)) for name in ('gross','maintenance','growth','net')},
        initialized=current.memory.respiration.initialized&donor.memory.respiration.initialized)
    hold=jax.tree.map(lambda a,b:jnp.where(current.isnew,b,a),hold,current.memory.respiration)
    buffers=jax.tree.map(lambda a,b:jnp.where(current.isnew,a,mean(a,b)),current.memory.carbon,donor.memory.carbon)
    # elapsed is the adapter's integration clock, not a native carbon amount.
    # Cohorts must share that clock; preserve its exact value through fusion.
    buffers=buffers._replace(elapsed=current.memory.carbon.elapsed)
    a=current.memory.year_net_uptake;b=donor.memory.year_net_uptake
    uptake=jnp.where(current.isnew,a,jnp.where((a==999.)|(b==999.),jnp.minimum(a,b),mean(a,b)))
    extra=current.memory.extra
    extra_valid=jnp.array(True)
    if extra is not None:
        receipt=extra_fusion(current,donor,proposed,shape)
        extra=receipt.memory;extra_valid=receipt.valid
    memory=current.memory._replace(respiration=hold,carbon=buffers,year_net_uptake=uptake,
        net_allocation=net_allocation,extra=extra)
    # Source keeps current phenology, conductance and C12 PFT L2FR.
    return proposed._replace(memory=memory),shape.valid&extra_valid&(current.memory.carbon.elapsed==donor.memory.carbon.elapsed)


def fuse_cohorts(initial,geometry,*,size_tolerance,age_tolerance,max_cohorts,pft_capacity,
        age_tracking=True,max_passes=256,extra_fusion=None):
    """Native tallest-first recipient and full-list donor traversal.

    geometry(current,donor,weighted_proposal) must return FusionGeometry from
    the chosen source allometries. It receives unmodified current elongations.
    Additional host memories require extra_fusion(current,donor,proposal,geometry);
    returning FusionExtra(memory,valid). The geometry receipt includes native
    c_area for hosts carrying that field. This
    function never guesses their weighting. Fixed scan bounds support reverse
    AD. Bound exhaustion, source tolerance >100, bad geometry or failed
    independent number/carbon journals roll back the complete inventory.
    Signed depleted carbon survives this pre-level-2 intermediate boundary.
    Hydraulics/CNP and additional diagnostic classes are not implicit defaults.
    """
    capacity=_capacity_check(initial)
    if not isinstance(max_passes,int) or max_passes<1:raise ValueError('positive static max_passes required')
    if not isinstance(max_cohorts,int) or max_cohorts<1:raise ValueError('positive static max_cohorts required')
    if initial.memory.extra is not None and extra_fusion is None:
        raise ValueError('explicit source fusion rules required for extra cohort memories')
    index=jnp.arange(capacity)
    valid=(cohort_inventory_valid(initial,pft_capacity,allow_depleted=True)
        &jnp.isfinite(size_tolerance)&(size_tolerance>0.)&jnp.isfinite(age_tolerance)&(age_tolerance>=0.))
    size=jnp.asarray(size_tolerance,dtype=initial.number.dtype)
    age=jnp.asarray(age_tolerance,dtype=initial.number.dtype)
    zero=jnp.array(0,jnp.int32)
    def active_pass(carry,_):
        inventory,size,age,more,ok,nf,np=carry
        run=more&ok
        start=jnp.min(jnp.where(inventory.active,index,capacity))
        def recipient_step(carry,_):
            inventory,current,ok,nf=carry
            last=jnp.max(jnp.where(inventory.active,index,-1))
            enabled=run&ok&(current<last)&(current<capacity)
            current=jnp.minimum(current,capacity-1)
            def donor_step(carry,donor):
                inventory,ok,nf=carry
                a=jax.tree.map(lambda x:x[current],inventory)
                b=jax.tree.map(lambda x:x[donor],inventory)
                eligible=enabled&ok&fusion_eligible(a,b,size,age,distinct=current!=donor)
                def merge(state):
                    inventory,ok,nf=state
                    result,good=_fuse_pair(a,b,geometry,extra_fusion)
                    updated=jax.tree.map(lambda x,y:x.at[current].set(y),inventory,result)
                    updated=updated._replace(active=updated.active.at[donor].set(False))
                    return updated,ok&good,nf+1
                return jax.lax.cond(eligible,merge,lambda x:x,(inventory,ok,nf)),None
            (inventory,ok,nf),_=jax.lax.scan(donor_step,(inventory,ok,nf),index)
            next_current=jnp.min(jnp.where(inventory.active&(index>current),index,capacity))
            return (inventory,jnp.where(enabled,next_current,capacity),ok,nf),None
        (inventory,_,ok,nf),_=jax.lax.scan(recipient_step,(inventory,start,ok,nf),None,length=capacity)
        need=run&(jnp.sum(inventory.active)>max_cohorts)
        size=jnp.where(need,size*1.1,size)
        age=jnp.where(need&age_tracking,age*1.1,age)
        # Source checks this even on the last completed pass.
        ok=ok&(~run|(size<=100.))
        return (inventory,size,age,need,ok,nf,np+run.astype(jnp.int32)),None
    def one_pass(carry,_):
        # Once the native stopping condition is met, skip the complete C^2
        # traversal rather than executing hundreds of disabled donor scans.
        return jax.lax.cond(carry[3]&carry[4],lambda c:active_pass(c,None)[0],lambda c:c,carry),None
    (proposal,size,age,more,valid,nf,np),_=jax.lax.scan(one_pass,
        (initial,size,age,jnp.any(initial.active),valid,zero,zero),None,length=max_passes)
    exhausted=more&valid
    # Native sorts only after all fusion passes. Stable ordering keeps the
    # surviving linked-list ancestry for equal resulting heights.
    order=jnp.argsort(jnp.where(proposal.active,-proposal.height,jnp.inf),stable=True)
    proposal=jax.tree.map(lambda x:x[order],proposal)
    mask=proposal.active
    proposal=jax.tree.map(lambda x:jnp.where(mask.reshape((capacity,)+(1,)*(x.ndim-1)),x,jnp.zeros_like(x)),proposal)
    proposal=proposal._replace(active=mask,pft=jnp.where(mask,proposal.pft,-1))
    carbon=lambda x:jnp.sum(carbon_total(active_pools(x.plants.carbon,x.active))*jnp.where(x.active,x.number,0.))
    number=lambda x:jnp.sum(jnp.where(x.active,x.number,0.))
    cres=carbon(proposal)-carbon(initial);nres=number(proposal)-number(initial)
    valid=(valid&~exhausted&cohort_inventory_valid(proposal,pft_capacity,allow_depleted=True)
        &jnp.isfinite(cres)&(jnp.abs(cres)<=1e-10*jnp.maximum(1.,jnp.abs(carbon(initial))))
        &jnp.isfinite(nres)&(jnp.abs(nres)<=1e-12*jnp.maximum(1.,jnp.abs(number(initial)))))
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposal,initial)
    return CohortFusion(selected,jnp.where(valid&mask,order,-1),jnp.where(valid,nf,0),np,
        size,age,exhausted,cres,nres,valid)
