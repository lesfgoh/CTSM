"""Native FatesRunningSummMod EMA clocks, sentinel state, copy and fusion."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .running_summary import FixedWindowDefinition,_nint


class ExponentialSummary(NamedTuple):
    definition: FixedWindowDefinition
    current_mean: object
    mean: object
    current_minimum: object  # native unused NaN sentinel, never differentiated
    minimum: object
    current_maximum: object
    maximum: object
    index: object


class ExponentialReceipt(NamedTuple):
    state: ExponentialSummary
    valid: object


def exponential_valid(state):
    d=state.definition
    for value in (state.index,d.count):
        if not jnp.issubdtype(jnp.asarray(value).dtype,jnp.integer):raise ValueError('integer EMA index/count required')
    valid=(jnp.isfinite(d.period)&(d.period>0.)&jnp.isfinite(d.update_period)&(d.update_period>0.)
        &(d.count>=1)&(jnp.abs(d.period/d.update_period-d.count)<=1e-30)
        &(state.index>=0)&(state.index<=d.count))
    for value in (state.current_mean,state.mean):
        valid=valid&jnp.where(state.index>0,jnp.isfinite(value),jnp.isfinite(value)|jnp.isnan(value))
    for value in state[3:7]:valid=valid&jnp.isnan(value)
    return valid


def initialize_exponential(initial_value,update_period,*,period=86400.,offset=None):
    """InitRSumm moving_ema_window; None means no initial sample.

    Initial sample without offset starts index one. With offset, index is
    min(NINT(offset/up_period),n_mem), including zero. Unknown index-zero means
    and all unused extrema keep native NaNs; they are not physical data.
    """
    has_value=initial_value is not None
    value=0. if initial_value is None else initial_value
    up,period,value=jnp.broadcast_arrays(*(jnp.asarray(x,dtype=jnp.result_type(x,1.)) for x in (update_period,period,value)))
    ratio=period/jnp.where(up>0.,up,1.);count=_nint(jnp.where(jnp.isfinite(ratio),ratio,0.))
    index=jnp.ones_like(count) if has_value else jnp.zeros_like(count)
    good=jnp.isfinite(value)
    if has_value and offset is not None:
        offset=jnp.broadcast_to(jnp.asarray(offset),count.shape)
        position=offset/jnp.where(up>0.,up,1.)
        index=jnp.minimum(_nint(jnp.where(jnp.isfinite(position),position,0.)),count)
        good=good&jnp.isfinite(offset)&(offset>=0.)
    nan=jnp.full_like(value,jnp.nan);mean=value if has_value else nan
    state=ExponentialSummary(FixedWindowDefinition(period,up,count),mean,mean,nan,nan,nan,nan,index)
    return ExponentialReceipt(state,good&exponential_valid(state))


def update_exponential(state,value):
    """One accepted source UpdateRSumm; ramp weight then cap at 1/n_mem."""
    value=jnp.broadcast_to(jnp.asarray(value),jnp.shape(state.index))
    index=jnp.minimum(state.definition.count,state.index+1)
    weight=1./jnp.maximum(index,1).astype(jnp.result_type(state.mean,1.))
    old=jnp.where(state.index>0,state.current_mean,0.)
    current=jnp.where(index==1,value,old*(1.-weight)+weight*value)
    proposed=state._replace(current_mean=current,mean=current,index=index)
    valid=exponential_valid(state)&jnp.isfinite(value)&exponential_valid(proposed)
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed,state)
    return ExponentialReceipt(selected,valid)


def _compatible(recipient,donor):
    if any(jnp.shape(a)!=jnp.shape(b) for a,b in zip(jax.tree.leaves(recipient),jax.tree.leaves(donor))):
        raise ValueError('matching EMA summary capacities required')
    valid=exponential_valid(recipient)&exponential_valid(donor)
    for a,b in zip(recipient.definition,donor.definition):valid=valid&(a==b)
    return valid


def copy_exponential(recipient,donor):
    """CopyFromDonor preserves recipient's globally configured definition."""
    valid=_compatible(recipient,donor)
    proposed=donor._replace(definition=recipient.definition)
    return ExponentialReceipt(jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed,recipient),valid)


def fuse_exponential(recipient,donor,recipient_weight):
    """FuseRSumm: donor index zero skips; unknown recipient copies donor.

    Both initialized summaries use source weighted means and max clock index.
    Unlike fixed windows, EMA clock indices need not match. Global cadence
    definitions must match; unused extrema remain their exact NaN sentinel.
    """
    valid=_compatible(recipient,donor);w=jnp.asarray(recipient_weight)
    if w.shape not in ((),jnp.shape(recipient.index)):raise ValueError('EMA weights must preserve summary capacity')
    valid=valid&jnp.isfinite(w)&(w>=0.)&(w<=1.)
    have_recipient=recipient.index>0;have_donor=donor.index>0
    values=[]
    for a,b in zip(recipient[1:3],donor[1:3]):
        safe_a=jnp.where(have_recipient,a,0.);safe_b=jnp.where(have_donor,b,0.)
        mean=jnp.where(have_recipient,safe_a*w+safe_b*(1.-w),safe_b)
        values.append(jnp.where(have_donor,mean,a))
    index=jnp.where(have_donor,jnp.maximum(recipient.index,donor.index),recipient.index)
    proposed=recipient._replace(current_mean=values[0],mean=values[1],index=index)
    valid=valid&exponential_valid(proposed)
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed,recipient)
    return ExponentialReceipt(selected,valid)
