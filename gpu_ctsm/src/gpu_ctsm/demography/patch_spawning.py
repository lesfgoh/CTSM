"""Native grouped treefall spawning traversal with atomic site commit.

Fire, logging and land-use-change spawning remain separate required modes.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .patch_fusion import patch_state_valid
from .patch_area import check_patch_area,patch_numbers
from .patch_treefall import TreefallLitterDiagnostics,TreefallImpact
from .canopy_transfer import _ordered_sum
from ..biogeochem.turnover import active_pools,carbon_total
from ..biogeochem.litter import litter_total


class CreatedPatch(NamedTuple):
    patch: object
    valid: object


class TreefallSpawning(NamedTuple):
    patches: object
    rates: object  # treefall rates consumed; inactive payloads masked
    next_identifier: object
    patch_numbers: object
    groups_created: object
    donated_area: object  # group (PFT outer, landuse inner)
    donor_trace: object  # group by source donor step, oldest -> youngest; -1 skipped
    donor_area_trace: object  # absolute area transferred by each traced donor
    litter_diagnostics: object  # summed absolute site increments
    impact_diagnostics: object  # group, donor step, original donor cohort slot
    impact_pft: object  # source zero-based PFT for each recorded impact row
    dead_number: object  # treefall deaths plus native sparse/depleted removals
    resize_error: object  # accumulated source numerical stock correction, kgC
    patch_overflow: object
    cohort_overflow: object
    area_residual: object
    number_residual: object
    carbon_residual: object
    valid: object


class _Carry(NamedTuple):
    patches: object
    rates: object
    identifier: object
    created: object
    area: object
    trace: object
    donor_area: object
    litter: object
    impact: object
    impact_pft: object
    dead: object
    resize: object
    patch_overflow: object
    cohort_overflow: object
    valid: object


def _insert_order(patches,new):
    """Original InsertPatch endpoint/interior tests, without sorting old patches."""
    capacity=patches.active.size;positions=jnp.arange(capacity+1)
    old=jnp.nonzero(patches.active,size=capacity,fill_value=-1)[0]
    order=jnp.concatenate((old,jnp.array([-1],jnp.int32)));count=jnp.sum(patches.active)
    pseudo=lambda p:-(p.landuse.astype(p.age.dtype)*1.e8+p.nocomp_label.astype(p.age.dtype)*1.e4)+p.age
    ages=pseudo(patches)[jnp.maximum(old,0)];age=pseudo(new)
    interior=jnp.min(jnp.where((jnp.arange(capacity)<count)&(age<ages),jnp.arange(capacity),capacity))
    point=jnp.where(count==0,0,jnp.where(age<=ages[0],0,
        jnp.where(age>=ages[jnp.maximum(count-1,0)],count,interior)))
    moved=order[jnp.maximum(positions-1,0)]
    order=jnp.where(positions==point,capacity,jnp.where((positions>point)&(positions<=count),moved,order))
    return order[:capacity],(count<capacity)&(point<=count)


def spawn_treefall(initial,rates,create_patch,transfer,cleanup,*,pft_capacity,n_landuse,
        site_area,next_identifier,nocomp=False,initial_patch_numbers=None):
    """Source treefall groups, area sum Y->O, donor transfers O->Y.

    Leaves are fixed-capacity patch-first in native youngest-to-oldest pointer
    order. rates are PRE-integration, jointly capped daily treefall rates.
    create_patch(area,landuse,nocomp_label,identifier) -> CreatedPatch must use
    configured source Create defaults, empty cohorts and zero complete litter.
    transfer(donor,receiver,AD) -> TreefallTransfer must call the actual mapped
    source producers. cleanup(patch) -> SpawnPatchCleanup runs after each donor
    and once after all donors for the new patch. It must use actual termination
    and cohort fusion in simulations; held callbacks are for control fixtures.
    Treefall-only execution must not be used when other disturbance modes have
    pending demand. This boundary does not clear their rates or LUH trackers.
    Patch/group/capacity failures restore the ENTIRE original site, rates,
    identifier counter and supplied patch numbers. No accepted prefix survives.
    """
    capacity=initial.active.size
    if initial.active.shape!=(capacity,) or capacity<1:raise ValueError('explicit fixed patch axis required')
    for value in jax.tree.leaves(initial):
        if jnp.ndim(value)<1 or jnp.shape(value)[0]!=capacity:raise ValueError('all fields must preserve the patch axis')
    rates=jnp.asarray(rates)
    if rates.shape!=(capacity,):raise ValueError('one daily treefall rate per patch required')
    if not isinstance(n_landuse,int) or n_landuse<1:raise ValueError('positive static land-use count required')
    if not isinstance(pft_capacity,int) or pft_capacity<1:raise ValueError('positive static PFT capacity required')
    if jnp.ndim(next_identifier)!=0 or jnp.asarray(next_identifier).dtype!=initial.identifier.dtype:
        raise ValueError('scalar identifier counter matching patch identity dtype required')
    if jnp.ndim(site_area)!=0:raise ValueError('pointwise site area required')
    previous=patch_numbers(initial) if initial_patch_numbers is None else jnp.asarray(initial_patch_numbers)
    if previous.shape!=(capacity,):raise ValueError('previous patch numbers must preserve capacity')
    indices=jnp.arange(capacity);m=initial.active
    def point(patches,i):return jax.tree.map(lambda x:x[i],patches)
    def put(patches,i,p):return jax.tree.map(lambda x,y:x.at[i].set(y),patches,p)
    def validate(p):return jax.lax.cond(p.active,lambda p:patch_state_valid(p,pft_capacity,nocomp=nocomp),lambda p:jnp.array(True),p)
    duplicate=jnp.any(m[:,None]&m[None,:]&(indices[:,None]!=indices[None,:])
        &(initial.identifier[:,None]==initial.identifier[None,:]))
    good=(jnp.all(jax.lax.map(validate,initial))&~duplicate&jnp.any(m)
        &jnp.all(jnp.where(m,(initial.landuse>=0)&(initial.landuse<=n_landuse),True))
        &jnp.all(jnp.where(m,jnp.isfinite(rates)&(rates>=0.)&(rates<=1.+1e-12),True))
        &jnp.all(jnp.where(m&(initial.landuse==0),rates==0.,True))
        &jnp.isfinite(site_area)&(site_area>0.))
    if nocomp:good=good&jnp.all(jnp.where(m,(initial.nocomp_label>=0)&(initial.nocomp_label<=pft_capacity),True))
    groups=n_landuse*((pft_capacity+1) if nocomp else 1)
    zero=jnp.array(0,initial.area.dtype)
    z=lambda shape:jnp.zeros(shape,initial.area.dtype)
    impact_shape=(groups,capacity,initial.cohorts.active.shape[1])
    litter=TreefallLitterDiagnostics(z((4,)),z((4,)),z((pft_capacity,)),z((pft_capacity,)))
    impact=TreefallImpact(z(impact_shape),z(impact_shape),z(impact_shape),jnp.array(True))
    state=_Carry(initial,rates,jnp.asarray(next_identifier),jnp.array(0,jnp.int32),
        jnp.zeros(groups,initial.area.dtype),jnp.full((groups,capacity),-1,initial.identifier.dtype),
        jnp.zeros((groups,capacity),initial.area.dtype),
        litter,impact,jnp.full(impact_shape,-1,jnp.int32),
        zero,zero,jnp.array(False),jnp.array(False),good)
    def cleanup_deaths(r):return jnp.sum(r.level_one.removed_number)+jnp.sum(r.level_two.removed_number)
    def group(g,state):
        landuse=g%n_landuse+1;label=g//n_landuse if nocomp else -9999
        p=state.patches
        match=p.active&(p.landuse==landuse)&((p.nocomp_label==label) if nocomp else True)
        effective=jnp.minimum(state.rates,1.)
        donation=jnp.where(match,p.area*effective,0.)
        donation=jnp.where(donation>1e-30,donation,0.)
        area=_ordered_sum(donation)
        def spawn(state):
            created=create_patch(area,landuse,label,state.identifier);receiver=created.patch
            empty=jnp.array(True)
            for value in jax.tree.leaves(receiver.litter):empty=empty&jnp.all(value==0.)
            valid=(created.valid&patch_state_valid(receiver,pft_capacity,nocomp=nocomp)
                &~jnp.any(receiver.cohorts.active)&empty&(receiver.area==area)&(receiver.age==0.)
                &(receiver.landuse==landuse)&(receiver.nocomp_label==label)
                &(receiver.identifier==state.identifier)
                &(state.identifier<jnp.iinfo(initial.identifier.dtype).max)
                &~jnp.any(state.patches.active&(state.patches.identifier==receiver.identifier)))
            state=state._replace(valid=state.valid&valid,area=state.area.at[g].set(area))
            def donor_step(k,carry):
                state,receiver=carry;i=capacity-1-k
                def move(carry):
                    state,receiver=carry;donor=point(state.patches,i)
                    receipt=transfer(donor,receiver,donation[i])
                    cleaned=cleanup(receipt.donor)
                    valid=receipt.valid&cleaned.valid
                    litter=jax.tree.map(jnp.add,state.litter,receipt.litter_diagnostics)
                    impact=TreefallImpact(state.impact.rate.at[g,k].set(receipt.impact_diagnostics.rate),
                        state.impact.carbon_flux.at[g,k].set(receipt.impact_diagnostics.carbon_flux),
                        state.impact.aboveground_flux.at[g,k].set(receipt.impact_diagnostics.aboveground_flux),
                        state.impact.valid&receipt.impact_diagnostics.valid)
                    state=state._replace(patches=put(state.patches,i,cleaned.patch),
                        rates=state.rates.at[i].set(0.),dead=state.dead+jnp.sum(receipt.counts.dead)+cleanup_deaths(cleaned),
                        trace=state.trace.at[g,k].set(donor.identifier),
                        donor_area=state.donor_area.at[g,k].set(donation[i]),
                        litter=litter,impact=impact,impact_pft=state.impact_pft.at[g,k].set(
                            jnp.where(donor.cohorts.active,donor.cohorts.pft,-1)),
                        cohort_overflow=state.cohort_overflow|receipt.overflow,valid=state.valid&valid)
                    return state,receipt.receiver
                return jax.lax.cond(state.valid&(donation[i]>0.),move,lambda c:c,(state,receiver))
            state,receiver=jax.lax.fori_loop(0,capacity,donor_step,(state,receiver))
            # InsertPatch precedes new-patch cleanup; this does not change the
            # point patch's producers, and insertion cannot create capacity.
            order,room=_insert_order(state.patches,receiver)
            cleaned=cleanup(receiver)
            combined=jax.tree.map(lambda x,y:jnp.concatenate((x,y[None,...])),state.patches,cleaned.patch)
            selected=jax.tree.map(lambda x:x[jnp.maximum(order,0)],combined)
            selected=selected._replace(active=(jnp.arange(capacity)<(jnp.sum(state.patches.active)+1)))
            r=jnp.concatenate((state.rates,jnp.zeros(1,state.rates.dtype)))[jnp.maximum(order,0)]
            return state._replace(patches=selected,rates=r,identifier=state.identifier+1,
                created=state.created+1,dead=state.dead+cleanup_deaths(cleaned),
                patch_overflow=state.patch_overflow|~room,valid=state.valid&room&cleaned.valid)
        state=jax.lax.cond(state.valid&(area>1e-30),spawn,lambda s:s,state)
        # Original checks area and sets patchno even for an empty group.
        def check(state):
            receipt=check_patch_area(state.patches,site_area)
            return state._replace(patches=receipt.patches,resize=state.resize+receipt.resize_error,
                valid=state.valid&receipt.valid)
        return jax.lax.cond(state.valid,check,lambda s:s,state)
    state=jax.lax.fori_loop(0,groups,group,state)
    def totals(patches):
        def one(p):
            def active(p):
                c=p.cohorts
                plants=jnp.sum(carbon_total(active_pools(c.plants.carbon,c.active))*jnp.where(c.active,c.number,0.))
                return jnp.array([p.area,plants+p.area*(litter_total(p.litter.pools)+jnp.sum(p.litter.seeds.viable+p.litter.seeds.germinated)),
                    jnp.sum(jnp.where(c.active,c.number,0.))])
            return jax.lax.cond(p.active,active,lambda p:jnp.zeros(3,initial.area.dtype),p)
        values=jax.lax.map(one,patches)
        return jnp.array([_ordered_sum(values[:,i][::-1]) for i in range(3)])
    before=totals(initial);after=totals(state.patches)
    ares=after[0]-before[0];cres=after[1]-before[1]-state.resize
    nres=after[2]+state.dead-before[2]
    valid=(state.valid&jnp.all(jax.lax.map(validate,state.patches))&jnp.isfinite(ares)&jnp.isfinite(cres)
        &(jnp.abs(after[0]-site_area)<=1e-10*jnp.maximum(1.,site_area))
        &jnp.isfinite(nres)&(jnp.abs(nres)<=1e-11*jnp.maximum(1.,before[2]))
        &(jnp.abs(cres)<=1e-10*jnp.maximum(1.,jnp.abs(before[1]))))
    select=lambda a,b:jax.tree.map(lambda x,y:jnp.where(valid,x,y),a,b)
    litter=jax.tree.map(lambda x:jnp.where(valid,x,0.),state.litter)
    impact=TreefallImpact(*(jnp.where(valid,x,0.) for x in state.impact[:3]),valid)
    return TreefallSpawning(select(state.patches,initial),jnp.where(valid,jnp.where(state.patches.active,state.rates,0.),rates),
        jnp.where(valid,state.identifier,next_identifier),jnp.where(valid,patch_numbers(state.patches),previous),
        jnp.where(valid,state.created,0),state.area,state.trace,state.donor_area,litter,impact,
        jnp.where(valid,state.impact_pft,-1),jnp.where(valid,state.dead,0.),
        jnp.where(valid,state.resize,0.),state.patch_overflow,state.cohort_overflow,ares,nres,cres,valid)
