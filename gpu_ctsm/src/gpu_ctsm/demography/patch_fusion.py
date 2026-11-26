"""Atomic native two-patch C12 transfer; patch-list traversal is separate."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .cohorts import _capacity_check,_native_recruit_order,cohort_inventory_valid
from .canopy import CanopyMemory
from .patch_litter import fuse_patch_litter,patch_litter_valid
from .patch_profile import patch_size_profile
from ..biogeochem.litter import litter_total
from ..biogeochem.turnover import carbon_total,active_pools


class PatchState(NamedTuple):
    identifier: object  # unique stable identity, not array position
    active: object
    area: object  # m2
    age: object  # years
    anthropogenic_age: object  # source primary-land unset -1e36 is retained arithmetically
    landuse: object  # native land_use_label
    nocomp_label: object
    layers: object  # source stored NCL_p, retained until canopy organization
    zstar: object
    cohorts: object
    canopy: CanopyMemory
    litter: object  # PatchLitter, including seed stocks and ALL pending flux receipts
    extra: object = None  # patch age class, fuel, histories and all other host fields


class PatchPairFusion(NamedTuple):
    recipient: PatchState
    donor: PatchState
    source_patch: object  # output cohort -> 0 recipient / 1 donor; inactive -1
    source_cohort: object
    profile: object
    overflow: object
    area_residual: object
    number_residual: object
    carbon_residual: object
    valid: object


def patch_state_valid(state,pft_capacity,*,nocomp=False):
    """Intermediate patch boundary: finite signed depletion/zero counts allowed."""
    capacity=_capacity_check(state.cohorts)
    if state.litter.seeds.viable.shape!=(pft_capacity,):
        raise ValueError('patch seed vectors must match global PFT capacity')
    for value in (state.identifier,state.active,state.area,state.age,state.anthropogenic_age,
            state.landuse,state.nocomp_label,state.layers,state.zstar):
        if jnp.ndim(value)!=0:raise ValueError('pointwise patch metadata required')
    for value in (state.identifier,state.landuse,state.nocomp_label,state.layers):
        if not jnp.issubdtype(jnp.asarray(value).dtype,jnp.integer):raise ValueError('integer patch identity/class metadata required')
    if jnp.asarray(state.active).dtype!=jnp.bool_:raise ValueError('boolean patch active mask required')
    if any(jnp.shape(x)!=(capacity,) for x in state.canopy):raise ValueError('canopy memory must preserve cohort capacity')
    valid=(jnp.isfinite(state.area)&(state.area>0.)&jnp.isfinite(state.age)&(state.age>=0.)
        &jnp.isfinite(state.anthropogenic_age)&jnp.isfinite(state.zstar)&(state.landuse>=0)&(state.layers>=1)
        &cohort_inventory_valid(state.cohorts,pft_capacity,allow_zero_number=True,allow_depleted=True)
        &patch_litter_valid(state.litter))
    for x in state.canopy:valid=valid&jnp.all(jnp.where(state.cohorts.active,jnp.isfinite(x),True))
    valid=valid&jnp.all(jnp.where(state.cohorts.active,state.canopy.crown_area>=0.,True))
    if nocomp:valid=valid&(state.nocomp_label>=0)
    return state.active&valid


def fuse_patch_pair(recipient,donor,*,pft_capacity,nocomp=False,extra_fusion=None):
    """Source fuse_2_patches: area means, then absolute-count cohort insertion.

    Donor cohorts move shortest first via native InsertCohort. Their complete
    per-individual fields and absolute numbers remain unchanged. No cohort
    fusion occurs here: the enclosing fuse_patches invokes it afterward.
    Additional patch state requires extra_fusion(recipient,donor,proposal,
    recipient_weight) -> FusionExtra(memory,valid). This must implement native
    summary clocks, fuel and diagnostics; generic weighting is not guessed.
    On failure both patches are restored. On success donor is inactive with
    zero area; its other payload is unspecified and MUST be masked by active.
    Patch linked-list removal/order is a required enclosing operation.
    """
    capacity=_capacity_check(recipient.cohorts);dcap=_capacity_check(donor.cohorts)
    if jax.tree.structure(recipient)!=jax.tree.structure(donor):raise ValueError('matching complete patch structures required')
    for a,b in zip(jax.tree.leaves(recipient.cohorts),jax.tree.leaves(donor.cohorts)):
        if a.shape[1:]!=b.shape[1:] or a.dtype!=b.dtype:raise ValueError('matching cohort trailing capacities and dtypes required')
    if (recipient.extra is not None) and extra_fusion is None:
        raise ValueError('explicit source fusion rules required for patch host memories')
    total=recipient.area+donor.area
    inv=1./jnp.where(total>0.,total,1.)
    mean=lambda a,b:(b*donor.area+a*recipient.area)*inv
    # Reverse donors to match the source's shortest-first insertion, including
    # ties. The native insertion helper follows all endpoint/interior tests.
    reversed_donor=jax.tree.map(lambda x:x[::-1],donor.cohorts)
    combined=jax.tree.map(lambda a,b:jnp.concatenate((a,b),axis=0),recipient.cohorts,reversed_donor)
    order,ordered=_native_recruit_order(recipient.cohorts.active,reversed_donor.active,combined.height)
    active_count=jnp.sum(recipient.cohorts.active)+jnp.sum(donor.cohorts.active)
    mask=jnp.arange(capacity)<active_count
    selected_index=jnp.maximum(order[:capacity],0)
    cohorts=jax.tree.map(lambda x:x[selected_index],combined)
    # Inactive payload is not read; do not duplicate an accepted active row.
    cohorts=cohorts._replace(active=mask,pft=jnp.where(mask,cohorts.pft,-1))
    combined_memory=jax.tree.map(lambda a,b:jnp.concatenate((a,b[::-1])),recipient.canopy,donor.canopy)
    canopy=jax.tree.map(lambda x:jnp.where(mask,x[selected_index],0.),combined_memory)
    litter=fuse_patch_litter(recipient.litter,donor.litter,recipient.area,donor.area)
    proposal=recipient._replace(area=total,age=mean(recipient.age,donor.age),
        anthropogenic_age=mean(recipient.anthropogenic_age,donor.anthropogenic_age),
        zstar=mean(recipient.zstar,donor.zstar),cohorts=cohorts,canopy=canopy,litter=litter.state)
    good=jnp.array(True)
    if recipient.extra is not None:
        receipt=extra_fusion(recipient,donor,proposal,recipient.area*inv)
        proposal=proposal._replace(extra=receipt.memory);good=receipt.valid
    profile=patch_size_profile(cohorts.plants.diameter,cohorts.number,cohorts.plants.carbon.structural,
        cohorts.pft,total,pft_capacity=pft_capacity,active=mask)
    def plant(s):return jnp.sum(carbon_total(active_pools(s.cohorts.plants.carbon,s.cohorts.active))*jnp.where(s.cohorts.active,s.cohorts.number,0.))
    def carbon(s):return plant(s)+s.area*(litter_total(s.litter.pools)+jnp.sum(s.litter.seeds.viable+s.litter.seeds.germinated))
    number=lambda s:jnp.sum(jnp.where(s.cohorts.active,s.cohorts.number,0.))
    cres=carbon(proposal)-carbon(recipient)-carbon(donor)
    nres=number(proposal)-number(recipient)-number(donor)
    ares=proposal.area-recipient.area-donor.area
    overflow=active_count>capacity
    valid=(patch_state_valid(recipient,pft_capacity,nocomp=nocomp)&patch_state_valid(donor,pft_capacity,nocomp=nocomp)
        &(recipient.identifier!=donor.identifier)&(recipient.landuse==donor.landuse)
        &((recipient.nocomp_label==donor.nocomp_label) if nocomp else True)
        &ordered&~overflow&litter.valid&good&profile.valid&patch_state_valid(proposal,pft_capacity,nocomp=nocomp)
        &jnp.isfinite(cres)&(jnp.abs(cres)<=1e-11*jnp.maximum(1.,jnp.abs(carbon(recipient))+jnp.abs(carbon(donor))))
        &jnp.isfinite(nres)&(jnp.abs(nres)<=1e-12*jnp.maximum(1.,number(recipient)+number(donor)))
        &jnp.isfinite(ares)&(jnp.abs(ares)<=1e-12*jnp.maximum(1.,total)))
    select=lambda a,b:jax.tree.map(lambda x,y:jnp.where(valid,x,y),a,b)
    removed=donor._replace(active=jnp.array(False),area=jnp.zeros_like(donor.area))
    donor_slot=selected_index-capacity
    source_patch=jnp.where(selected_index<capacity,0,1)
    source_cohort=jnp.where(selected_index<capacity,selected_index,dcap-1-donor_slot)
    return PatchPairFusion(select(proposal,recipient),select(removed,donor),jnp.where(valid&mask,source_patch,-1),
        jnp.where(valid&mask,source_cohort,-1),profile,overflow,ares,nres,cres,valid)


class PatchCohortFusion(NamedTuple):
    patch: PatchState
    fusions: object
    exhausted: object
    valid: object


def fuse_patch_cohorts(initial,geometry,*,pft_capacity,size_tolerance,age_tolerance,
        max_cohorts,age_tracking=True,max_passes=256,nocomp=False,extra_fusion=None):
    """Native post-patch cohort fusion, carrying cached area/yesterday together.

    This intentionally does NOT recompute the patch's cached structural profile:
    native fuse_2_patches computed that before this consumer. The caller owns
    profile refresh at the original PFT/pass boundaries.
    """
    from .fusion import fuse_cohorts,FusionExtra
    has_extra=initial.cohorts.memory.extra is not None
    if has_extra and extra_fusion is None:raise ValueError('explicit cohort host-memory fusion rules required')
    def host(s):return s._replace(memory=s.memory._replace(extra=s.memory.extra['host']))
    c=initial.cohorts
    working=c._replace(memory=c.memory._replace(extra={'host':c.memory.extra,'canopy':initial.canopy}))
    def shape(a,b,p):return geometry(host(a),host(b),host(p))
    def memories(a,b,p,g):
        n=a.number+b.number
        yesterday=(a.number*a.memory.extra['canopy'].yesterday_layer+b.number*b.memory.extra['canopy'].yesterday_layer)/n
        memory=CanopyMemory(g.crown_area,yesterday)
        extra=None;good=jnp.array(True)
        if has_extra:
            receipt=extra_fusion(host(a),host(b),host(p),g)
            extra=receipt.memory;good=receipt.valid
        return FusionExtra({'host':extra,'canopy':memory},good)
    receipt=fuse_cohorts(working,shape,size_tolerance=size_tolerance,age_tolerance=age_tolerance,
        max_cohorts=max_cohorts,pft_capacity=pft_capacity,age_tracking=age_tracking,
        max_passes=max_passes,extra_fusion=memories)
    proposed=initial._replace(cohorts=host(receipt.inventory),canopy=receipt.inventory.memory.extra['canopy'])
    valid=receipt.valid&patch_state_valid(proposed,pft_capacity,nocomp=nocomp)
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed,initial)
    return PatchCohortFusion(selected,jnp.where(valid,receipt.fusions,0),receipt.exhausted,valid)
