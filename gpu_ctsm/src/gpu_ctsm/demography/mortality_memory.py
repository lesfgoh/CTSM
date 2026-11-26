"""Native cohort mortality diagnostics carried through structural operations."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class CohortMortalityMemory(NamedTuple):
    total: object  # native dmort, carried independently of diagnostic components
    starvation: object  # cmort
    hydraulic: object  # hmort
    background: object  # bmort
    freezing: object  # frmort
    size: object  # smort
    age: object  # asmort
    damage: object  # dgmort; native fusion retains recipient, does not average
    logging_direct: object
    logging_collateral: object
    logging_infrastructure: object
    logging_degradation: object


class MortalityMemoryReceipt(NamedTuple):
    state: CohortMortalityMemory
    valid: object


def new_mortality_memory(shape=(),*,dtype=None):
    """Native new-cohort dmort/logging zeros and unknown diagnostic sentinels.

    ZeroValues leaves natural component diagnostics uninitialized. Represent
    those unknowns explicitly as NaN; they must not be consumed as rates.
    """
    zero=jnp.zeros(shape,dtype=dtype);unknown=jnp.full_like(zero,jnp.nan)
    return CohortMortalityMemory(zero,unknown,unknown,unknown,unknown,unknown,unknown,unknown,
        zero,zero,zero,zero)


def mortality_memory_valid(state,*,isnew=False,active=True):
    shape=jnp.shape(state.total)
    if any(jnp.shape(value)!=shape for value in state):raise ValueError('matching mortality diagnostic axes required')
    if any(jnp.shape(value) not in ((),shape) for value in (active,isnew)):
        raise ValueError('mortality masks must preserve diagnostic axes')
    m=jnp.asarray(active,bool);new=jnp.asarray(isnew,bool)
    valid=jnp.array(True)
    for value in (state.total,*state[8:]):
        valid=valid&jnp.where(m,jnp.isfinite(value)&(value>=0.),True)
    for value in state[1:8]:
        known=jnp.isfinite(value)&(value>=0.)
        valid=valid&jnp.where(m,known|(new&jnp.isnan(value)),True)
    return valid


def memory_from_natural_rates(rates,*,active=True):
    """Selected non-hydraulic/damage-off snapshot, logging disabled explicitly."""
    m=jnp.asarray(active,bool)
    clean=lambda x:jnp.where(m,x,0.)
    zero=jnp.zeros_like(clean(rates.total))
    state=CohortMortalityMemory(clean(rates.total),clean(rates.starvation),clean(rates.hydraulic),
        clean(rates.background),clean(rates.freezing),clean(rates.size),clean(rates.age),zero,
        zero,zero,zero,zero)
    valid=jnp.where(m,rates.valid,True)&mortality_memory_valid(state,active=m)
    return MortalityMemoryReceipt(state,valid)


def fuse_mortality_memory(recipient,donor,recipient_number,donor_number,*,isnew=False):
    """Original mature n-weighted diagnostics, new-cohort retention and dgmort quirk."""
    if any(jnp.shape(a)!=jnp.shape(b) for a,b in zip(recipient,donor)):
        raise ValueError('matching cohort mortality memory capacities required')
    n1,n2=jnp.asarray(recipient_number),jnp.asarray(donor_number);n=n1+n2
    if any(jnp.shape(value) not in ((),jnp.shape(recipient.total)) for value in (n1,n2,isnew)):
        raise ValueError('cohort counts must preserve mortality diagnostic axes')
    new=jnp.asarray(isnew,bool)
    valid=(mortality_memory_valid(recipient,isnew=new)&mortality_memory_valid(donor,isnew=new)
        &jnp.isfinite(n1)&jnp.isfinite(n2)&(n1>=0.)&(n2>=0.)&(n>0.))
    values=[]
    for i,(a,b) in enumerate(zip(recipient,donor)):
        if i==7:values.append(a);continue
        # Unknown new diagnostics are retained, never used in weighted math.
        a_safe=jnp.where(new,0.,a);b_safe=jnp.where(new,0.,b)
        mean=(n1*a_safe+n2*b_safe)/jnp.where(n>0.,n,1.)
        values.append(jnp.where(new,a,mean))
    state=CohortMortalityMemory(*values)
    valid=valid&mortality_memory_valid(state,isnew=new)
    return MortalityMemoryReceipt(jax.tree.map(lambda a,b:jnp.where(valid,a,b),state,recipient),valid)


def copy_treefall_mortality(state,canopy_layer,*,active=True,isnew=False):
    """Native Copy + top-canopy NaN diagnostic writes before n=0 copies are freed."""
    top=jnp.asarray(active,bool)&(jnp.asarray(canopy_layer)==1)
    # dmort is copied even on discarded top cohorts; every component and
    # logging diagnostic becomes NaN there. Surviving lower copies are exact.
    values=[state.total]+[jnp.where(top,jnp.nan,value) for value in state[1:]]
    proposal=CohortMortalityMemory(*values)
    valid=mortality_memory_valid(state,isnew=isnew,active=active)
    return MortalityMemoryReceipt(proposal,valid)
