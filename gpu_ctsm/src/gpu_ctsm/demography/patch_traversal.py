"""Native youngest-first patch fusion with bounded full-list pointer semantics."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .patch_fusion import fuse_patch_pair,patch_state_valid
from .patch_profile import patch_size_profile,patch_fusion_decision,PATCH_DBH_LOWER_EDGES
from .canopy_transfer import _ordered_sum
from ..biogeochem.turnover import carbon_total,active_pools
from ..biogeochem.litter import litter_total


class PatchFusion(NamedTuple):
    patches: object  # PatchState leaves stacked patch-first, youngest -> oldest
    source_index: object
    profiles: object  # exact native cache (can predate final cohort fusion)
    passes: object  # completed passes per land-use category
    patch_fusions: object
    cohort_fusions: object
    profile_tolerance: object
    merge_trace: object  # donor/recipient stable identifiers, unused rows -1
    exhausted: object
    cohort_overflow: object
    cohort_exhausted: object
    primary_fraction_residual: object
    area_residual: object
    number_residual: object
    carbon_residual: object
    valid: object


class _Carry(NamedTuple):
    patches: object
    profiles: object
    tolerance: object
    valid: object
    patch_fusions: object
    cohort_fusions: object
    overflow: object
    cohort_exhausted: object
    trace: object


def fuse_patches(initial,cohort_step,*,pft_capacity,maxpatches_by_landuse,profile_tolerance,
        site_area,nocomp=False,max_passes=256,patch_extra=None,initial_profiles=None):
    """Original fuse_patches ordering, tolerance reset and profile ownership.

    Every initial leaf has a leading fixed patch capacity. Active slots must
    follow native youngest-to-oldest pointer order; age averaging never sorts
    them. cohort_step(point_patch) returns PatchCohortFusion and must invoke the
    actual configured source producer for simulations. maxpatches_by_landuse
    is a static tuple for native labels 1..N. Bareground label zero is excluded.
    Fixed bounds reject the complete site on exhaustion; no prefix commits.
    """
    capacity=initial.active.size
    if initial.active.shape!=(capacity,) or capacity<1:raise ValueError('explicit fixed patch axis required')
    for leaf in jax.tree.leaves(initial):
        if jnp.ndim(leaf)<1 or jnp.shape(leaf)[0]!=capacity:raise ValueError('all patch fields must preserve the leading capacity')
    if not isinstance(max_passes,int) or max_passes<1:raise ValueError('positive static pass bound required')
    limits=tuple(maxpatches_by_landuse)
    if not limits or any(not isinstance(n,int) or n<0 for n in limits):raise ValueError('static nonnegative land-use patch limits required')
    if jnp.ndim(profile_tolerance)!=0 or jnp.ndim(site_area)!=0:raise ValueError('pointwise site area and profile tolerance required')
    nland=len(limits);indices=jnp.arange(capacity,dtype=jnp.int32)
    shape=(capacity,pft_capacity,len(PATCH_DBH_LOWER_EDGES))
    previous=jnp.zeros(shape,initial.area.dtype) if initial_profiles is None else jnp.asarray(initial_profiles)
    if previous.shape!=shape:raise ValueError('initial profile cache must preserve patch/PFT/DBH axes')
    def point(patches,i):return jax.tree.map(lambda x:x[i],patches)
    def put(patches,i,value):return jax.tree.map(lambda x,y:x.at[i].set(y),patches,value)
    def next_patch(patches,i):return jnp.min(jnp.where(patches.active&(indices>i),indices,capacity))
    def first_patch(patches):return jnp.min(jnp.where(patches.active,indices,capacity))
    def profile(patch):
        c=patch.cohorts
        return patch_size_profile(c.plants.diameter,c.number,c.plants.carbon.structural,c.pft,
            patch.area,pft_capacity=pft_capacity,active=c.active)
    def validate(patch):
        return jax.lax.cond(patch.active,lambda p:patch_state_valid(p,pft_capacity,nocomp=nocomp),lambda p:jnp.array(True),patch)
    valid=jnp.all(jax.lax.map(validate,initial))
    m=initial.active
    duplicate=jnp.any((initial.identifier[:,None]==initial.identifier[None,:])&m[:,None]&m[None,:]&(indices[:,None]!=indices[None,:]))
    valid=(valid&~duplicate&jnp.all(jnp.where(m,(initial.landuse>=0)&(initial.landuse<=nland),True))
        &(jnp.sum(m&(initial.landuse==0))<=1)&jnp.isfinite(profile_tolerance)&(profile_tolerance>=0.)
        &jnp.isfinite(site_area)&(site_area>0.))
    if nocomp:valid=valid&jnp.all(jnp.where(m,(initial.nocomp_label>=0)&(initial.nocomp_label<=pft_capacity),True))
    zero=jnp.array(0,jnp.int32)
    state=_Carry(initial,previous,jnp.asarray(profile_tolerance,initial.area.dtype),valid,zero,zero,jnp.array(False),jnp.array(False),jnp.full((capacity,2),-1,initial.identifier.dtype))
    def refresh(state):
        def one(patch):
            def active(p):
                r=profile(p)
                return r.value,r.valid
            return jax.lax.cond(patch.active,active,lambda p:(jnp.zeros(shape[1:],initial.area.dtype),jnp.array(True)),patch)
        profiles,good=jax.lax.map(one,state.patches)
        return state._replace(profiles=profiles,valid=state.valid&jnp.all(good))
    def one_group(state,landuse,label):
        state=refresh(state)
        def outer(carry,_):
            state,current=carry
            def inner(carry,_):
                state,current,target=carry
                enabled=state.valid&(current<capacity)&(target<capacity)
                def compare(carry):
                    state,current,target=carry
                    a=point(state.patches,current);b=point(state.patches,target)
                    decision=patch_fusion_decision(state.profiles[current],a.age,a.landuse,a.nocomp_label,
                        state.profiles[target],b.age,b.landuse,b.nocomp_label,state.tolerance,nocomp=nocomp,distinct=current!=target)
                    classes=(a.landuse==landuse)&(b.landuse==landuse)
                    if nocomp:classes=classes&(a.nocomp_label==label)&(b.nocomp_label==label)
                    eligible=a.active&b.active&classes&decision.fuse
                    def merge(args):
                        state,current,target=args
                        # Native saves donor%older BEFORE unlinking the donor.
                        older=next_patch(state.patches,current)
                        receipt=fuse_patch_pair(b,a,pft_capacity=pft_capacity,nocomp=nocomp,extra_fusion=patch_extra)
                        fused=cohort_step(receipt.recipient)
                        patches=put(put(state.patches,current,receipt.donor),target,fused.patch)
                        profiles=state.profiles.at[current].set(0.).at[target].set(receipt.profile.value)
                        good=receipt.valid&fused.valid
                        state=state._replace(patches=patches,profiles=profiles,tolerance=jnp.asarray(profile_tolerance,state.tolerance.dtype),
                            valid=state.valid&good,patch_fusions=state.patch_fusions+1,
                            cohort_fusions=state.cohort_fusions+fused.fusions,
                            overflow=state.overflow|receipt.overflow,cohort_exhausted=state.cohort_exhausted|fused.exhausted,
                            trace=state.trace.at[state.patch_fusions].set(jnp.stack((a.identifier,b.identifier))))
                        return state,older,target
                    return jax.lax.cond(eligible,merge,lambda x:x,(state,current,target))
                state,current,target=jax.lax.cond(enabled,compare,lambda x:x,(state,current,target))
                # Target pointer follows its updated older link after deletion.
                target=jnp.where(target<capacity,next_patch(state.patches,target),capacity)
                return (state,current,target),None
            def traverse(args):
                state,current=args
                (state,current,_),_=jax.lax.scan(inner,(state,current,first_patch(state.patches)),None,length=capacity)
                # This extra source advance is intentional, including after
                # current changed to saved donor%older inside the target loop.
                current=jnp.where(current<capacity,next_patch(state.patches,current),capacity)
                return state,current
            return jax.lax.cond(state.valid&(current<capacity),traverse,lambda x:x,(state,current)),None
        (state,_),_=jax.lax.scan(outer,(state,first_patch(state.patches)),None,length=capacity)
        return state
    pass_counts=jnp.zeros(nland,jnp.int32);any_exhausted=jnp.array(False)
    for landuse,maximum in enumerate(limits,1):
        def one_pass(carry,_):
            state,more,count=carry
            enabled=state.valid&more
            def attempt(state):
                def group_step(state,label):return one_group(state,landuse,label),None
                labels=jnp.arange(pft_capacity+1,dtype=jnp.int32) if nocomp else jnp.zeros(1,jnp.int32)
                state,_=jax.lax.scan(group_step,state,labels)
                count=jnp.sum(state.patches.active&(state.patches.landuse==landuse))
                need=count>maximum
                tolerance=jnp.where(need,state.tolerance*1.1,state.tolerance)
                return state._replace(tolerance=tolerance,valid=state.valid&(~need|(tolerance<=100.))),need
            state,more=jax.lax.cond(enabled,attempt,lambda s:(s,more),state)
            return (state,more,count+enabled.astype(jnp.int32)),None
        (state,more,count),_=jax.lax.scan(one_pass,(state,jnp.array(True),zero),None,length=max_passes)
        any_exhausted=any_exhausted|(state.valid&more)
        state=state._replace(valid=state.valid&~more)
        pass_counts=pass_counts.at[landuse-1].set(count)
    order=jnp.argsort(~state.patches.active,stable=True)
    proposal=jax.tree.map(lambda x:x[order],state.patches)
    profiles=state.profiles[order]
    def totals(patches):
        def one(p):
            def active(p):
                c=p.cohorts
                plant=jnp.sum(carbon_total(active_pools(c.plants.carbon,c.active))*jnp.where(c.active,c.number,0.))
                carbon=plant+p.area*(litter_total(p.litter.pools)+jnp.sum(p.litter.seeds.viable+p.litter.seeds.germinated))
                return jnp.stack((p.area,jnp.sum(jnp.where(c.active,c.number,0.)),carbon,jnp.where(p.landuse==1,p.area,0.)))
            return jax.lax.cond(p.active,active,lambda p:jnp.zeros(4,initial.area.dtype),p)
        values=jax.lax.map(one,patches)
        return jnp.stack([_ordered_sum(values[:,i]) for i in range(4)])
    before=totals(initial);after=totals(proposal);residual=after-before
    valid=state.valid&jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<=1e-11*jnp.maximum(1.,jnp.abs(before))))
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposal,initial)
    inv_site=1./jnp.where(site_area>0.,site_area,1.)
    def primary_fraction(patches):
        area=jnp.where(patches.active&(patches.landuse==1),patches.area,0.)
        return _ordered_sum(area*inv_site)
    primary=primary_fraction(proposal)-primary_fraction(initial)
    return PatchFusion(selected,jnp.where(valid&proposal.active,order,-1),jnp.where(valid,profiles,previous),pass_counts,
        jnp.where(valid,state.patch_fusions,0),jnp.where(valid,state.cohort_fusions,0),state.tolerance,jnp.where(valid,state.trace,-1),any_exhausted,
        state.overflow,state.cohort_exhausted,primary,residual[0],residual[1],residual[2],valid)
