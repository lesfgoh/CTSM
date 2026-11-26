"""FATES daily respiration holds and source methane root-respiration export."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class FatesRespirationHold(NamedTuple):
    gross: jax.Array  # kgC/individual/year, source gpp_acc_hold
    maintenance: jax.Array
    growth: jax.Array
    net: jax.Array
    initialized: jax.Array


class RespirationHoldProposal(NamedTuple):
    state: FatesRespirationHold
    valid: jax.Array


def respiration_hold_valid(hold):
    valid=jnp.array(True)
    for field in hold[:4]:
        if jnp.shape(field)!=hold.initialized.shape:raise ValueError('preserve cohort hold capacity')
        valid=valid&jnp.all(jnp.where(hold.initialized,jnp.isfinite(field),True))
    for field in hold[:3]:valid=valid&jnp.all(jnp.where(hold.initialized,field>=0.,True))
    return valid


def cold_respiration_hold(cohort_capacity):
    """Unknown source holds get zero payload + explicit uninitialized mask.

    Source new cohorts skip export, not an assumed zero respiring mature
    cohort. A non-new cohort with no initialized hold must be rejected.
    """
    zero=jnp.zeros(cohort_capacity,dtype=jnp.float64)
    return FatesRespirationHold(zero,zero,zero,zero,jnp.zeros(cohort_capacity,bool))


def prepare_respiration_hold(old,budget,days_per_year,*,active=True):
    """EDMain normal physiology: publish daily budget before grazing/reset.

    budget is the actual DailyCarbonBudget from a completed day. Publishing
    remains part of the outer midnight transaction, not each physical record.
    """
    active=jnp.broadcast_to(jnp.asarray(active,bool),old.gross.shape)
    fields=(budget.gross,budget.maintenance,budget.growth,budget.net)
    if any(jnp.shape(x)!=old.gross.shape for x in fields):raise ValueError('explicit per-cohort daily budget/hold mapping required')
    valid=(jnp.all(jnp.where(active,budget.valid,True))&jnp.isfinite(days_per_year)&(days_per_year>0.)
        &jnp.all(jnp.stack([jnp.all(jnp.where(active,jnp.isfinite(x),True)) for x in fields])))
    candidate=FatesRespirationHold(*(jnp.where(active,x*days_per_year,prior)
        for x,prior in zip(fields,old[:4])),old.initialized|active)
    selected=jax.tree.map(lambda new,prior:jnp.where(valid,new,prior),candidate,old)
    return RespirationHoldProposal(selected,valid)


class FatesRootRespiration(NamedTuple):
    value: jax.Array  # gC/m2 site/s per physical soil layer
    cohort: jax.Array  # gC/m2 site/s per cohort, before depth distribution
    valid: jax.Array


def fates_root_respiration(hold,cohort_number,site_area,aboveground_fraction,root_fraction,isnew,*,active=True):
    """FatesSoilBGCFluxMod root_resp, normal non-bare cohort branch.

    Inputs follow source oldest-patch/tallest-cohort traversal for serial
    accumulation. Count is individuals, site area m2: do not substitute
    patch density without its patch/site area conversion. Annual conversion
    uses FatesConstants' fixed 365 days, independently of host-year length.
    """
    count=jnp.asarray(cohort_number);roots=jnp.asarray(root_fraction)
    n=count.size
    if count.ndim!=1 or roots.ndim!=2 or roots.shape[0]!=n or hold.gross.shape!=(n,):
        raise ValueError('pointwise cohort by physical-soil mapping required')
    mask=jnp.broadcast_to(jnp.asarray(active,bool),count.shape)&~jnp.asarray(isnew,bool)
    agb=jnp.broadcast_to(jnp.asarray(aboveground_fraction),count.shape)
    mr=jnp.where(mask,hold.maintenance,0.);gr=jnp.where(mask,hold.growth,0.)
    density=jnp.where(mask,count,0.)/jnp.where(site_area>0.,site_area,1.)
    cohort=(mr+gr)*(1./365.)*1000.*(1./86400.)*density*(1.-jnp.where(mask,agb,0.))
    mapped=cohort[:,None]*jnp.where(mask[:,None],roots,0.)
    value=jax.lax.scan(lambda total,row:(total+row,None),jnp.zeros(roots.shape[1],mapped.dtype),mapped)[0]
    valid=(jnp.isfinite(site_area)&(site_area>0.)
        &jnp.all(jnp.where(mask,hold.initialized&jnp.isfinite(mr)&(mr>=0.)&jnp.isfinite(gr)&(gr>=0.)
            &jnp.isfinite(count)&(count>=0.)&jnp.isfinite(agb)&(agb>=0.)&(agb<=1.),True))
        &jnp.all(jnp.where(mask[:,None],jnp.isfinite(roots)&(roots>=0.),True))
        &jnp.all(jnp.where(mask,jnp.abs(jnp.sum(roots,axis=-1)-1.)<1e-10,True))
        &jnp.all(jnp.isfinite(value)&(value>=0.)))
    return FatesRootRespiration(value,cohort,valid)
