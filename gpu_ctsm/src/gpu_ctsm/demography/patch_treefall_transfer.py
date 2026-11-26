"""Atomic single-donor treefall spawning transfer, before cohort cleanup."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .cohorts import _capacity_check,_native_recruit_order
from .patch_fusion import patch_state_valid
from .patch_treefall import treefall_counts,donate_unburned_litter,treefall_mortality_litter,treefall_impact_diagnostics
from ..biogeochem.turnover import carbon_total,active_pools
from ..biogeochem.litter import litter_total


class TreefallTransfer(NamedTuple):
    donor: object
    receiver: object
    counts: object
    litter_diagnostics: object
    impact_diagnostics: object
    source_patch: object  # receiver output cohort -> 0 existing receiver / 1 donor copy
    source_cohort: object
    overflow: object
    number_residual: object  # survivors + deaths - original
    carbon_residual: object
    valid: object


def donate_treefall_patch(donor,receiver,donated_area,mortality_rate,root_fraction,
        tissue_parameters,storage_to_seed,*,pft_capacity,disturbance_fraction,
        understory_death,years_per_day=1./365.,nocomp=False,cohort_copy=None,patch_copy=None,donor_update=None):
    """Original one-donor treefall transfer, inserting positive survivors only.

    Receiver is pre-created with TOTAL grouped disturbed area and zero age;
    its area does not grow with each donor. Source donor order is imposed by
    the enclosing spawning traversal. All represented per-individual memories
    copy; layer/yesterday become one. An explicit cohort_copy(donor,copies)
    -> FusionExtra(extra,valid) is required for cohort extras (including native
    mortality diagnostics). patch_copy(donor,receiver,proposal) must implement
    CopyPatchMeansTimers, fuel and other host fields, rather than averaging.
    donor_update(donor,proposal) -> FusionExtra(extra,valid) must rescale any
    unresolved disturbance/LUH rates in host state after the donor area shrinks.
    Subsequent donor/new-patch terminate1/fuse/terminate2/Sort are REQUIRED and
    are deliberately separate boundaries. No cohort capacity truncation commits.
    """
    capacity=_capacity_check(receiver.cohorts);dcap=_capacity_check(donor.cohorts)
    if jax.tree.structure(donor)!=jax.tree.structure(receiver):raise ValueError('matching complete patch structures required')
    for a,b in zip(jax.tree.leaves(receiver.cohorts),jax.tree.leaves(donor.cohorts)):
        if a.shape[1:]!=b.shape[1:] or a.dtype!=b.dtype:raise ValueError('matching cohort trailing capacities and dtypes required')
    if donor.cohorts.memory.extra is not None and cohort_copy is None:
        raise ValueError('explicit source copy rules required for cohort host memories')
    if receiver.extra is not None and patch_copy is None:
        raise ValueError('explicit source copy rules required for patch host memories')
    if donor.extra is not None and donor_update is None:
        raise ValueError('explicit source update rules required for donor host memories')
    s=donor.cohorts
    counts=treefall_counts(s.number,mortality_rate,s.canopy_layer,tissue_parameters.woody,
        donor.area,donated_area,disturbance_fraction,understory_death,years_per_day,active=s.active)
    impact=treefall_impact_diagnostics(counts,s.plants.carbon,tissue_parameters.aboveground_fraction,active=s.active)
    donation=donate_unburned_litter(donor.litter,receiver.litter,donor.area,donated_area,receiver.area)
    deaths=treefall_mortality_litter(donation.donor,donation.receiver,s.plants.carbon,counts.dead,
        s.plants.diameter,s.pft,root_fraction,tissue_parameters,storage_to_seed,
        donor.area,donated_area,receiver.area,active=s.active)
    copies=s._replace(number=counts.copied,canopy_layer=jnp.where(s.active,1,s.canopy_layer),
        active=s.active&(counts.copied>0.))
    extra_valid=jnp.array(True)
    if s.memory.extra is not None:
        copied=cohort_copy(donor,copies)
        copies=copies._replace(memory=copies.memory._replace(extra=copied.memory));extra_valid=copied.valid
    # Source FreeMemory/deallocate discards n<=0 before InsertCohort.
    reversed_copies=jax.tree.map(lambda x:x[::-1],copies)
    combined=jax.tree.map(lambda a,b:jnp.concatenate((a,b)),receiver.cohorts,reversed_copies)
    order,ordered=_native_recruit_order(receiver.cohorts.active,reversed_copies.active,combined.height)
    count=jnp.sum(receiver.cohorts.active)+jnp.sum(copies.active)
    mask=jnp.arange(capacity)<count;index=jnp.maximum(order[:capacity],0)
    inventory=jax.tree.map(lambda x:x[index],combined)
    inventory=inventory._replace(active=mask,pft=jnp.where(mask,inventory.pft,-1))
    copied_canopy=donor.canopy._replace(yesterday_layer=jnp.where(s.active,1.,donor.canopy.yesterday_layer))
    canopy=jax.tree.map(lambda a,b:jnp.concatenate((a,b[::-1])),receiver.canopy,copied_canopy)
    canopy=jax.tree.map(lambda x:jnp.where(mask,x[index],0.),canopy)
    proposed_donor=donor._replace(area=donor.area-donated_area,
        cohorts=s._replace(number=counts.remaining),litter=deaths.donor)
    if donor.extra is not None:
        updated=donor_update(donor,proposed_donor)
        proposed_donor=proposed_donor._replace(extra=updated.memory);extra_valid=extra_valid&updated.valid
    anthropogenic_age=jnp.where(donor.landuse>1,
        receiver.anthropogenic_age+donor.anthropogenic_age*(donated_area/receiver.area),
        receiver.anthropogenic_age)
    proposed_receiver=receiver._replace(cohorts=inventory,canopy=canopy,litter=deaths.receiver,
        anthropogenic_age=anthropogenic_age)
    if receiver.extra is not None:
        copied=patch_copy(donor,receiver,proposed_receiver)
        proposed_receiver=proposed_receiver._replace(extra=copied.memory);extra_valid=extra_valid&copied.valid
    def plants(patch):
        s=patch.cohorts
        return jnp.sum(carbon_total(active_pools(s.plants.carbon,s.active))*jnp.where(s.active,s.number,0.))
    carbon=lambda p:plants(p)+p.area*(litter_total(p.litter.pools)+jnp.sum(p.litter.seeds.viable+p.litter.seeds.germinated))
    number=lambda p:jnp.sum(jnp.where(p.cohorts.active,p.cohorts.number,0.))
    # Receiver already owns grouped area, so only donor's area shrinks here;
    # original receiver stock baseline is already counted over that whole area.
    cres=carbon(proposed_donor)+carbon(proposed_receiver)-carbon(donor)-carbon(receiver)
    nres=number(proposed_donor)+number(proposed_receiver)+jnp.sum(counts.dead)-number(donor)-number(receiver)
    overflow=count>capacity
    valid=(patch_state_valid(donor,pft_capacity,nocomp=nocomp)&patch_state_valid(receiver,pft_capacity,nocomp=nocomp)
        &(donor.identifier!=receiver.identifier)&(donor.landuse==receiver.landuse)
        &((donor.nocomp_label==receiver.nocomp_label) if nocomp else True)
        &(donated_area>0.)&~overflow&ordered&extra_valid&counts.valid&impact.valid&donation.valid&deaths.valid
        &patch_state_valid(proposed_donor,pft_capacity,nocomp=nocomp)
        &patch_state_valid(proposed_receiver,pft_capacity,nocomp=nocomp)
        &jnp.isfinite(cres)&(jnp.abs(cres)<=1e-10*jnp.maximum(1.,jnp.abs(carbon(donor))+jnp.abs(carbon(receiver))))
        &jnp.isfinite(nres)&(jnp.abs(nres)<=1e-12*jnp.maximum(1.,number(donor)+number(receiver))))
    select=lambda a,b:jax.tree.map(lambda x,y:jnp.where(valid,x,y),a,b)
    source_patch=jnp.where(index<capacity,0,1)
    source_cohort=jnp.where(index<capacity,index,dcap-1-(index-capacity))
    diagnostics=jax.tree.map(lambda x:jnp.where(valid,x,0.),deaths.diagnostics)
    impact=impact._replace(rate=jnp.where(valid,impact.rate,0.),carbon_flux=jnp.where(valid,impact.carbon_flux,0.),
        aboveground_flux=jnp.where(valid,impact.aboveground_flux,0.),valid=valid)
    return TreefallTransfer(select(proposed_donor,donor),select(proposed_receiver,receiver),counts,diagnostics,impact,
        jnp.where(valid&mask,source_patch,-1),jnp.where(valid&mask,source_cohort,-1),overflow,nres,cres,valid)
