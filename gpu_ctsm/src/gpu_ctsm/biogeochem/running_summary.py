"""FatesRunningSummMod fixed-window summaries as explicit differentiable state."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class FixedWindowDefinition(NamedTuple):
    period: jax.Array
    update_period: jax.Array
    count: jax.Array


class FixedWindowSummary(NamedTuple):
    definition: FixedWindowDefinition
    current_mean: jax.Array
    mean: jax.Array  # latest COMPLETED window; source GetMean
    current_minimum: jax.Array
    minimum: jax.Array
    current_maximum: jax.Array
    maximum: jax.Array
    index: jax.Array


class FixedWindowUpdate(NamedTuple):
    state: FixedWindowSummary
    completed: jax.Array
    valid: jax.Array


def _nint(value):
    magnitude=jnp.abs(value);whole=jnp.floor(magnitude)
    nearest=whole+(magnitude-whole>=.5).astype(magnitude.dtype)
    return jnp.where(value<0.,-nearest,nearest).astype(jnp.int32)


def initialize_fixed_window(initial_value,update_period,*,period=86400.,offset=0.):
    """Source fixed-window InitRSumm, including offset and initial min/max.

    Cadence and offset must divide/alignment-match exactly (source debug
    checks). No incomplete-window mean is reported. Patch tveg24 uses
    initial_value=288.15 K, period=86400 s, offset=current time of day.
    """
    value,up,period,offset=jnp.broadcast_arrays(*(jnp.asarray(x,dtype=jnp.result_type(x,1.))
        for x in (initial_value,update_period,period,offset)))
    ratio=period/jnp.where(up>0.,up,1.)
    rounded=_nint(jnp.where(jnp.isfinite(ratio),ratio,0.))
    safe_count=jnp.maximum(rounded,1)
    position=offset/jnp.where(up>0.,up,1.)
    count=_nint(jnp.where(jnp.isfinite(position),position,0.))
    index=jnp.mod(count,safe_count)
    mean=index.astype(value.dtype)/safe_count.astype(value.dtype)*value
    state=FixedWindowSummary(FixedWindowDefinition(period,up,rounded),mean,value,value,value,value,value,index)
    valid=(jnp.isfinite(value)&jnp.isfinite(up)&(up>0.)&jnp.isfinite(period)&(period>0.)
        &jnp.isfinite(offset)&(offset>=0.)&(rounded>=1)&(jnp.abs(rounded-ratio)<=1e-30)
        &(jnp.abs(count-position)<=1e-30))
    return FixedWindowUpdate(state,jnp.zeros_like(valid),valid)


def update_fixed_window(state,value):
    """Exactly one source UpdateRSumm call, not one per adaptive trial.

    Latest mean/min/max hold until count updates complete a window. On
    completion, current mean resets to zero and extrema to +/- HUGE(real64).
    The initial value participates in the first window's extrema even when
    the initial offset is zero, as in source. Proposals require outer commit.
    """
    if not jnp.issubdtype(jnp.asarray(state.index).dtype,jnp.integer):raise ValueError('summary index must be integer')
    if not jnp.issubdtype(jnp.asarray(state.definition.count).dtype,jnp.integer):raise ValueError('window count must be integer')
    d=state.definition
    value=jnp.asarray(value,dtype=jnp.result_type(state.current_mean,1.))
    index=state.index+1
    weight=d.update_period/jnp.where(d.period>0.,d.period,1.)
    current=state.current_mean+value*weight
    minimum=jnp.minimum(state.current_minimum,value);maximum=jnp.maximum(state.current_maximum,value)
    completed=index==d.count
    huge=jnp.finfo(current.dtype).max
    new=FixedWindowSummary(d,jnp.where(completed,0.,current),jnp.where(completed,current,state.mean),
        jnp.where(completed,huge,minimum),jnp.where(completed,minimum,state.minimum),
        jnp.where(completed,-huge,maximum),jnp.where(completed,maximum,state.maximum),jnp.where(completed,0,index))
    valid=jnp.isfinite(value)&(state.index>=0)&(state.index<d.count)&(d.count>=1)&\
        jnp.isfinite(d.period)&(d.period>0.)&jnp.isfinite(d.update_period)&(d.update_period>0.)&\
        (jnp.abs(d.period/d.update_period-d.count)<=1e-30)
    for x in state[1:-1]:valid=valid&jnp.isfinite(x)
    valid=valid&jnp.isfinite(current)
    return FixedWindowUpdate(new,completed,valid)


class FixedWindowFusion(NamedTuple):
    state: FixedWindowSummary
    valid: jax.Array


def fuse_fixed_window(recipient,donor,recipient_weight):
    """Native fixed-window FuseRSumm, including index-zero no-op.

    Globally defined cadence and both clock indices must match. Native skips
    all weighted updates when donor index is zero, even if completed-window
    means are already populated. Keep this source boundary behavior rather
    than averaging completed means at midnight. EMA summaries are separate.
    """
    if any(jnp.shape(a)!=jnp.shape(b) for a,b in zip(jax.tree.leaves(recipient),jax.tree.leaves(donor))):
        raise ValueError('matching fixed-window summary capacities required')
    if not jnp.issubdtype(jnp.asarray(recipient.index).dtype,jnp.integer) or not jnp.issubdtype(jnp.asarray(donor.index).dtype,jnp.integer):
        raise ValueError('integer source summary indices required')
    for count in (recipient.definition.count,donor.definition.count):
        if not jnp.issubdtype(jnp.asarray(count).dtype,jnp.integer):raise ValueError('integer window count required')
    w=jnp.asarray(recipient_weight);d=recipient.definition
    if w.shape not in ((),jnp.shape(recipient.index)):
        raise ValueError('recipient weights must preserve summary capacity')
    valid=(jnp.isfinite(w)&(w>=0.)&(w<=1.)&(recipient.index==donor.index)
        &(recipient.index>=0)&(recipient.index<d.count)&(d.count>=1)
        &jnp.isfinite(d.period)&(d.period>0.)&jnp.isfinite(d.update_period)&(d.update_period>0.)
        &(jnp.abs(d.period/d.update_period-d.count)<=1e-30))
    for a,b in zip(d,donor.definition):valid=valid&(a==b)
    for value in (*recipient[1:-1],*donor[1:-1]):valid=valid&jnp.isfinite(value)
    take=donor.index!=0
    values=[jnp.where(take,a*w+b*(1.-w),a) for a,b in zip(recipient[1:-1],donor[1:-1])]
    proposed=FixedWindowSummary(d,*values,recipient.index)
    for value in values:valid=valid&jnp.isfinite(value)
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed,recipient)
    return FixedWindowFusion(selected,valid)


def copy_fixed_window(recipient,donor):
    """Source CopyFromDonor; differing positions are copied, not averaged."""
    if any(jnp.shape(a)!=jnp.shape(b) for a,b in zip(jax.tree.leaves(recipient),jax.tree.leaves(donor))):
        raise ValueError('matching fixed-window summary capacities required')
    d=recipient.definition
    valid=(jnp.isfinite(d.period)&(d.period>0.)&jnp.isfinite(d.update_period)&(d.update_period>0.)
        &(d.count>=1)&(jnp.abs(d.period/d.update_period-d.count)<=1e-30))
    for state in (recipient,donor):
        for value in (state.index,state.definition.count):
            if not jnp.issubdtype(jnp.asarray(value).dtype,jnp.integer):raise ValueError('integer source summary clock required')
        valid=valid&(state.index>=0)&(state.index<state.definition.count)
        for value in state[1:-1]:valid=valid&jnp.isfinite(value)
    for a,b in zip(d,donor.definition):valid=valid&(a==b)
    proposed=donor._replace(definition=d)
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed,recipient)
    return FixedWindowFusion(selected,valid)
