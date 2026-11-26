"""Pre-growth source patch disturbance snapshot and carried mortality memory."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..demography.mortality_memory import (new_mortality_memory,memory_from_natural_rates,
    mortality_memory_valid,fuse_mortality_memory,copy_treefall_mortality)
from ..demography.patch_treefall import treefall_area_rate,cap_daily_disturbance
from ..demography.patch_fusion import patch_state_valid
from ..demography.patch_history import copy_patch_histories, fuse_patch_histories
from ..demography.fusion import FusionExtra


class SourceCohortMemory(NamedTuple):
    mortality: object
    mortality_initialized: object
    host: object = None


class SourcePatchDisturbance(NamedTuple):
    patch: object  # selected mortality memory and refreshed native c_area cache
    rates: object  # DisturbanceRates, treefall/fire/logging/LUH plus transition vector
    valid: object


def copy_treefall_patch_history(donor, receiver, proposal):
    """Copy the native running histories to the newly disturbed patch."""
    if set(receiver.extra) != {'histories'}:
        raise ValueError('additional patch state requires explicit treefall copy rules')
    receipt = copy_patch_histories(receiver.extra['histories'], donor.extra['histories'])
    return FusionExtra({'histories': receipt.state}, receipt.valid)


def retain_treefall_donor_history(donor, proposal):
    """Donor area loss leaves its intensive running histories intact."""
    if set(donor.extra) != {'histories'}:
        raise ValueError('additional patch state requires explicit donor area update rules')
    return FusionExtra(donor.extra, jnp.array(True))


def donate_cheng_treefall_patch(donor, receiver, area, traits, pft_roots, woody, *, enabled=True):
    """Transfer Panama treefall with pinned mortality and tissue parameters."""
    from ..biogeophys.root_profiles import map_pft
    from ..demography.patch_treefall_transfer import donate_treefall_patch
    from .cheng_fates_traits import map_fates_seed_litter

    cohorts = donor.cohorts
    mortality = cohorts.memory.extra.mortality.total
    fraction = traits.treefall.disturbance_fraction if enabled else 0.
    zeros = jnp.zeros(len(traits.pft_names))
    seed, tissue = map_fates_seed_litter(traits, cohorts, woody=woody,
        external_import=zeros, dispersal_fraction=zeros, disturbance_fraction=fraction)
    roots = map_pft(pft_roots, cohorts.pft, trailing_axes=1, active=cohorts.active)
    receipt = donate_treefall_patch(donor, receiver, area, mortality, roots.values, tissue,
        seed.storage_reproduction_fraction, pft_capacity=zeros.size, disturbance_fraction=fraction,
        understory_death=traits.treefall.understory_death, cohort_copy=copy_treefall_source_memory,
        patch_copy=copy_treefall_patch_history, donor_update=retain_treefall_donor_history)
    return receipt._replace(valid=receipt.valid & jnp.all(roots.valid))


def fuse_source_patch_history(recipient, donor, proposal, recipient_weight):
    """Combine running histories with the native patch fusion rules."""
    if set(recipient.extra) != {'histories'}:
        raise ValueError('additional patch state requires explicit fusion rules')
    receipt = fuse_patch_histories(
        recipient.extra['histories'], donor.extra['histories'], recipient_weight)
    return FusionExtra({'histories': receipt.state}, receipt.valid)


def initialize_source_cohort_memory(capacity,*,host=None,dtype=None):
    """Allocate pre-first-mortality memory; not a biological cold initializer.

    The source must calculate mortality before mature cohorts consume it.
    Current recruits retain native dmort zero and unknown component diagnostics.
    """
    if not isinstance(capacity,int) or capacity<1:raise ValueError('positive static cohort capacity required')
    return SourceCohortMemory(new_mortality_memory((capacity,),dtype=dtype),jnp.zeros(capacity,bool),host)


def source_cohort_memory_valid(memory,*,active=True,isnew=False):
    if (jnp.shape(memory.mortality_initialized)!=jnp.shape(memory.mortality.total)
            or jnp.asarray(memory.mortality_initialized).dtype!=jnp.bool_):
        raise ValueError('boolean mortality initialization flags must preserve cohort axes')
    return (mortality_memory_valid(memory.mortality,active=active,isnew=isnew)
        &jnp.where(active,jnp.asarray(isnew,bool)|memory.mortality_initialized,True))


def _host(inventory):
    return inventory._replace(memory=inventory.memory._replace(extra=inventory.memory.extra.host))


def fuse_source_cohort_memory(current,donor,proposal,geometry,*,host_fusion=None):
    """Source fusion adapter for carried mortality plus explicit other host fields."""
    a=current.memory.extra;b=donor.memory.extra
    if not isinstance(a,SourceCohortMemory) or not isinstance(b,SourceCohortMemory):
        raise ValueError('typed source cohort memory required')
    receipt=fuse_mortality_memory(a.mortality,b.mortality,current.number,donor.number,isnew=current.isnew)
    valid=(jnp.all(receipt.valid)&jnp.all(source_cohort_memory_valid(a,isnew=current.isnew,active=current.active))
        &jnp.all(source_cohort_memory_valid(b,isnew=donor.isnew,active=donor.active)))
    extra=a.host
    if extra is not None:
        if host_fusion is None:raise ValueError('explicit fusion rules required for remaining host memories')
        host=host_fusion(_host(current),_host(donor),_host(proposal),geometry)
        extra=host.memory;valid=valid&host.valid
    memory=SourceCohortMemory(receipt.state,a.mortality_initialized&b.mortality_initialized,extra)
    return FusionExtra(memory,valid)


def copy_treefall_source_memory(donor,copies,*,host_copy=None):
    """Treefall Copy adapter; discarded top-copy mortality diagnostics become NaN."""
    a=donor.cohorts.memory.extra
    if not isinstance(a,SourceCohortMemory):raise ValueError('typed source cohort memory required')
    receipt=copy_treefall_mortality(a.mortality,donor.cohorts.canopy_layer,
        active=donor.cohorts.active,isnew=donor.cohorts.isnew)
    valid=jnp.all(receipt.valid)&jnp.all(source_cohort_memory_valid(a,
        isnew=donor.cohorts.isnew,active=donor.cohorts.active))
    extra=a.host
    if extra is not None:
        if host_copy is None:raise ValueError('explicit copy rules required for remaining host memories')
        d=donor._replace(cohorts=_host(donor.cohorts))
        host=host_copy(d,_host(copies));extra=host.memory;valid=valid&host.valid
    return FusionExtra(SourceCohortMemory(receipt.state,a.mortality_initialized,extra),valid)


def prepare_source_patch_disturbance(initial,mortality,crown_geometry,woody,disturbance_fraction,
        other_disturbance,landuse_rates,*,pft_capacity,years_per_day=1./365.,nocomp=False):
    """Native pre-growth disturbance_rates snapshot for the selected rate mode.

    mortality is the actual pre-growth SourceMortalitySnapshot. Match its
    counts/age/diameter/storage to the patch before refreshing carea_allom.
    crown_geometry(inventory) returns native per-individual .value/.valid,
    exactly as canopy organization. Explicit other_disturbance supplies the
    remaining three disturbance modes; no silent zero-demand policy is chosen.
    All rates receive the joint .999 cap. The stored mortality and area cache
    commit together; failure restores the complete input patch. Host state
    must allocate SourceCohortMemory before entering compiled daily execution.
    Logging mortality is disabled in this selected producer; positive logging
    area demand is rejected rather than paired with invented zero cohort rates.
    """
    s=initial.cohorts;m=s.active
    if not isinstance(s.memory.extra,SourceCohortMemory):raise ValueError('initialize typed source cohort memory before daily execution')
    other=jnp.asarray(other_disturbance);landuse=jnp.asarray(landuse_rates)
    if other.shape!=(3,) or landuse.ndim!=1:raise ValueError('three other disturbance modes and explicit landuse axis required')
    for value in (mortality.number,mortality.age,mortality.diameter,mortality.storage):
        if jnp.shape(value)!=s.number.shape:raise ValueError('matching pre-growth snapshot cohort axis required')
    match=jnp.array(True)
    for a,b in ((mortality.number,s.number),(mortality.age,s.age),(mortality.diameter,s.plants.diameter),
            (mortality.storage,s.plants.carbon.storage)):
        match=match&jnp.all(jnp.where(m,a==b,True))
    natural=memory_from_natural_rates(mortality.rates,active=m)
    geometry=crown_geometry(_host(s))
    if jnp.shape(geometry.value)!=s.number.shape:raise ValueError('one per-individual crown area per cohort required')
    per=jnp.where(m,geometry.value,0.);area=per*jnp.where(m,s.number,0.)
    rate,area_valid=treefall_area_rate(area,natural.state.total,s.canopy_layer,woody,initial.area,
        disturbance_fraction,years_per_day,active=m)
    rates=cap_daily_disturbance(jnp.concatenate((jnp.atleast_1d(rate),other)),landuse)
    memory=s.memory.extra._replace(mortality=natural.state,mortality_initialized=s.memory.extra.mortality_initialized|m)
    proposal=initial._replace(cohorts=s._replace(memory=s.memory._replace(extra=memory)),
        canopy=initial.canopy._replace(crown_area=area))
    valid=(patch_state_valid(initial,pft_capacity,nocomp=nocomp)&mortality.valid&match
        &jnp.all(natural.valid)&jnp.all(jnp.where(m,geometry.valid,True))&area_valid&rates.valid
        &(other[1]==0.)
        &jnp.all(source_cohort_memory_valid(memory,active=m,isnew=s.isnew))
        &patch_state_valid(proposal,pft_capacity,nocomp=nocomp))
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposal,initial)
    return SourcePatchDisturbance(selected,rates,valid)
