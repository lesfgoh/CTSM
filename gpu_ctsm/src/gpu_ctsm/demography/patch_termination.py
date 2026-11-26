"""Native small-patch neighbor fusion, retries and rare-landuse removal."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .patch_fusion import fuse_patch_pair,patch_state_valid
from .patch_area import check_patch_area,patch_numbers
from .canopy_transfer import _ordered_sum
from ..biogeochem.turnover import active_pools,carbon_total
from ..biogeochem.litter import litter_total


class PatchTermination(NamedTuple):
    patches: object
    source_index: object
    patch_number: object
    landuse_allowed: object
    merge_trace: object
    fusions: object
    steps: object
    warnings: object
    fallbacks: object
    exhausted: object
    cycle_failure: object
    self_fusion: object
    cohort_overflow: object
    area_failure: object
    area_correction: object
    resize_error: object
    area_residual: object
    number_residual: object
    carbon_residual: object
    valid: object


class _State(NamedTuple):
    patches: object
    allowed: object
    valid: object
    fusions: object
    warnings: object
    fallbacks: object
    cycle_failure: object
    self_fusion: object
    overflow: object
    trace: object


def terminate_patches(initial,driver_landuse,landuse_allowed,min_landuse_fraction,site_area,
        *,pft_capacity,nocomp=False,patch_extra=None,max_steps=None,initial_patch_numbers=None):
    """Source terminate_patches; pair fusion is followed by NO cohort fusion.

    Stacked patch leaves follow youngest-to-oldest pointer order. Driver landuse
    fractions are an explicit actual boundary, not inferred from internal area.
    Full source neighbor preferences, >10 retry condition, label adoption and
    rare-class removal are retained. Static bounds reject the complete site.
    Source fallback self-fusion is explicitly invalid, never approximated by a
    different target. Final area correction exports its numerical C12 receipt.
    """
    capacity=initial.active.size
    if initial.active.shape!=(capacity,) or capacity<1:raise ValueError('explicit fixed patch axis required')
    for x in jax.tree.leaves(initial):
        if jnp.ndim(x)<1 or jnp.shape(x)[0]!=capacity:raise ValueError('all patch fields must preserve leading capacity')
    driver=jnp.asarray(driver_landuse);allowed=jnp.asarray(landuse_allowed)
    if driver.ndim!=1 or driver.size<1 or allowed.shape!=driver.shape or allowed.dtype!=jnp.bool_:
        raise ValueError('matching explicit driver landuse and boolean allowed vectors required')
    nland=driver.size
    if jnp.ndim(min_landuse_fraction)!=0 or jnp.ndim(site_area)!=0:raise ValueError('pointwise site area/minimum landuse fraction required')
    bound=(capacity+1)*(capacity+11) if max_steps is None else max_steps
    if not isinstance(bound,int) or bound<1:raise ValueError('positive static patch-step bound required')
    previous_numbers=patch_numbers(initial) if initial_patch_numbers is None else jnp.asarray(initial_patch_numbers)
    if previous_numbers.shape!=(capacity,) or not jnp.issubdtype(previous_numbers.dtype,jnp.integer):
        raise ValueError('integer previous patch numbers must preserve capacity')
    indices=jnp.arange(capacity,dtype=jnp.int32);zero=jnp.array(0,jnp.int32)
    def point(patches,i):return jax.tree.map(lambda x:x[i],patches)
    def put(patches,i,p):return jax.tree.map(lambda x,y:x.at[i].set(y),patches,p)
    def first(patches):return jnp.min(jnp.where(patches.active,indices,capacity))
    def older(patches,i):return jnp.min(jnp.where(patches.active&(indices>i),indices,capacity))
    def younger(patches,i):return jnp.max(jnp.where(patches.active&(indices<i),indices,-1))
    def validate(p):return jax.lax.cond(p.active,lambda p:patch_state_valid(p,pft_capacity,nocomp=nocomp),lambda p:jnp.array(True),p)
    m=initial.active
    valid=jnp.all(jax.lax.map(validate,initial))
    duplicate=jnp.any((initial.identifier[:,None]==initial.identifier[None,:])&m[:,None]&m[None,:]&(indices[:,None]!=indices[None,:]))
    valid=(valid&~duplicate&jnp.all(jnp.where(m,(initial.landuse>=0)&(initial.landuse<=nland),True))
        &jnp.all(jnp.isfinite(driver)&(driver>=0.)&(driver<=1.))&jnp.isfinite(site_area)&(site_area>0.)
        &jnp.isfinite(min_landuse_fraction)&(min_landuse_fraction>=0.)&(min_landuse_fraction<=1.))
    if nocomp:valid=valid&jnp.all(jnp.where(m,(initial.nocomp_label>=0)&(initial.nocomp_label<=pft_capacity),True))
    state=_State(initial,allowed,valid,zero,zero,zero,jnp.array(False),jnp.array(False),jnp.array(False),
        jnp.full((capacity,2),-1,initial.identifier.dtype))
    def merge(state,donor,recipient):
        distinct=donor!=recipient
        def execute(state):
            a=point(state.patches,recipient);b=point(state.patches,donor)
            result=fuse_patch_pair(a,b,pft_capacity=pft_capacity,nocomp=nocomp,extra_fusion=patch_extra)
            patches=put(put(state.patches,donor,result.donor),recipient,result.recipient)
            return state._replace(patches=patches,valid=state.valid&result.valid,
                trace=state.trace.at[state.fusions].set(jnp.stack((b.identifier,a.identifier))),
                fusions=state.fusions+1,overflow=state.overflow|result.overflow)
        state=jax.lax.cond(state.valid&distinct,execute,lambda s:s,state)
        return state._replace(valid=state.valid&distinct,self_fusion=state.self_fusion|~distinct)
    def adopt(state,current,neighbor):
        a=point(state.patches,current);b=point(state.patches,neighbor)
        a=a._replace(landuse=b.landuse,anthropogenic_age=b.anthropogenic_age)
        return state._replace(patches=put(state.patches,current,a))
    def ordinary(state,current,cycles):
        eligible=(current!=first(state.patches))|(state.patches.area[current]<=.0001)
        def attempt(state):
            target=older(state.patches,current)
            def try_older(state):
                same=state.patches.landuse[current]==state.patches.landuse[target]
                allowed=same|(cycles>0)
                def do(state):
                    state=jax.lax.cond(same,lambda s:s,lambda s:adopt(s,current,target),state)
                    return merge(state,target,current)
                return jax.lax.cond(allowed,do,lambda s:s,state),allowed
            state,got=jax.lax.cond(target<capacity,try_older,lambda s:(s,jnp.array(False)),state)
            target=younger(state.patches,current)
            def try_younger(state):
                same=state.patches.landuse[current]==state.patches.landuse[target]
                def do(state):
                    state=jax.lax.cond(same,lambda s:s,lambda s:adopt(s,current,target),state)
                    return merge(state,target,current)
                return jax.lax.cond(same|(cycles>0),do,lambda s:s,state)
            return jax.lax.cond(state.valid&~got&(target>=0),try_younger,lambda s:s,state)
        return jax.lax.cond(eligible,attempt,lambda s:s,state)
    def no_competition(state,current,cycles):
        patches=state.patches
        matching=patches.active&(indices!=current)&(patches.landuse==patches.landuse[current])&(patches.nocomp_label==patches.nocomp_label[current])
        donor=jnp.min(jnp.where(matching,indices,capacity))
        def missing(state):return state._replace(warnings=state.warnings+1)
        return jax.lax.cond(donor<capacity,lambda s:merge(s,donor,current),missing,state)
    def internal_landuse(patches):
        def add(vector,i):
            label=patches.landuse[i]
            active=patches.active[i]&(label>0)
            area=jnp.where(active,patches.area[i],0.)/jnp.where(site_area>0.,site_area,1.)
            return vector.at[jnp.clip(label-1,0,nland-1)].add(area),None
        return jax.lax.scan(add,jnp.zeros(nland,initial.area.dtype),indices[::-1])[0]
    def fallback(state,current):
        label=state.patches.landuse[current]
        vector=internal_landuse(state.patches)
        at=jnp.clip(label-1,0,nland-1)
        rare=(label>0)&((driver[at]<min_landuse_fraction)|(vector[at]<min_landuse_fraction))
        def remove_class(state):
            start=first(state.patches)
            def select(largest,i):
                take=state.patches.active[i]&(state.patches.area[i]>state.patches.area[largest])&(state.patches.nocomp_label[i]!=0)
                return jnp.where(take,i,largest),None
            largest=jax.lax.scan(select,start,indices)[0]
            def donate(state,_):
                candidates=state.patches.active&(state.patches.landuse==label)
                donor=jnp.min(jnp.where(candidates,indices,capacity))
                def do(state):
                    a=point(state.patches,donor);b=point(state.patches,largest)
                    a=a._replace(landuse=b.landuse,nocomp_label=b.nocomp_label,anthropogenic_age=b.anthropogenic_age)
                    state=state._replace(patches=put(state.patches,donor,a))
                    return merge(state,donor,largest)
                return jax.lax.cond(state.valid&(donor<capacity),do,lambda s:s,state),None
            state,_=jax.lax.scan(donate,state,None,length=capacity)
            return state._replace(allowed=state.allowed.at[at].set(False),fallbacks=state.fallbacks+1)
        state=jax.lax.cond(rare,remove_class,lambda s:s,state)
        return state._replace(valid=state.valid&rare,cycle_failure=state.cycle_failure|~rare)
    def step(carry,_):
        state,current,cycles,steps=carry
        enabled=state.valid&(current<capacity)
        def visit(args):
            state,current,cycles,steps=args
            small=state.patches.area[current]<=.01
            rule=no_competition if nocomp else ordinary
            state=jax.lax.cond(small,lambda s:rule(s,current,cycles),lambda s:s,state)
            advance=state.patches.area[current]>.0001
            following=older(state.patches,current)
            current=jnp.where(advance,following,current)
            cycles=jnp.where(advance,0,cycles+1)
            def rescue(state):
                state=fallback(state,current)
                return state,first(state.patches),jnp.array(0,jnp.int32)
            state,current,cycles=jax.lax.cond(state.valid&(cycles>10),rescue,lambda s:(s,current,cycles),state)
            return state,current,cycles,steps+1
        return jax.lax.cond(enabled,visit,lambda x:x,(state,current,cycles,steps)),None
    (state,current,cycles,steps),_=jax.lax.scan(step,(state,first(initial),zero,zero),None,length=bound)
    exhausted=state.valid&(current<capacity)
    state=state._replace(valid=state.valid&~exhausted)
    area=check_patch_area(state.patches,site_area)
    state=state._replace(patches=area.patches,valid=state.valid&area.valid)
    order=jnp.argsort(~state.patches.active,stable=True)
    proposal=jax.tree.map(lambda x:x[order],state.patches)
    numbers=patch_numbers(proposal)
    def totals(patches):
        def one(p):
            def active(p):
                c=p.cohorts
                plant=jnp.sum(carbon_total(active_pools(c.plants.carbon,c.active))*jnp.where(c.active,c.number,0.))
                carbon=plant+p.area*(litter_total(p.litter.pools)+jnp.sum(p.litter.seeds.viable+p.litter.seeds.germinated))
                return jnp.stack((p.area,jnp.sum(jnp.where(c.active,c.number,0.)),carbon))
            return jax.lax.cond(p.active,active,lambda p:jnp.zeros(3,initial.area.dtype),p)
        values=jax.lax.map(one,patches)
        return jnp.stack([_ordered_sum(values[::-1,i]) for i in range(3)])
    before=totals(initial);after=totals(proposal)
    residual=after-before-jnp.stack((jnp.where(area.adjusted,area.delta,0.),jnp.array(0.,initial.area.dtype),area.resize_error))
    valid=state.valid&jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<=1e-11*jnp.maximum(1.,jnp.abs(before))))
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposal,initial)
    return PatchTermination(selected,jnp.where(valid&proposal.active,order,-1),jnp.where(valid,numbers,previous_numbers),
        jnp.where(valid,state.allowed,allowed),jnp.where(valid,state.trace,-1),jnp.where(valid,state.fusions,0),steps,
        state.warnings,jnp.where(valid,state.fallbacks,0),exhausted,state.cycle_failure,state.self_fusion,state.overflow,
        ~area.valid,area.delta,jnp.where(valid,area.resize_error,0.),residual[0],residual[1],residual[2],valid)
