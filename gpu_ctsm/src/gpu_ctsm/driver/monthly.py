"""Conservative monthly accumulation on explicit model-calendar bounds."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class MonthlyLedger(NamedTuple):
    bounds: jax.Array  # increasing model seconds, nmonth+1
    integrals: object  # PyTree, month first; same units as record integrals
    coverage: jax.Array  # accepted seconds in each month
    records: jax.Array  # number of accepted records overlapping each month
    next_time: jax.Array


class MonthlyStep(NamedTuple):
    state: MonthlyLedger
    valid: jax.Array


def _bounds_valid(bounds):
    return jnp.all(jnp.isfinite(bounds))&jnp.all(jnp.diff(bounds)>0.)


def initialize_monthly(bounds,value_template):
    """Explicit bounds avoid Gregorian/leap assumptions in historical means."""
    bounds=jnp.asarray(bounds)
    if bounds.ndim!=1 or bounds.size<2:raise ValueError('increasing monthly bounds required')
    n=bounds.size-1
    totals=jax.tree.map(lambda x:jnp.zeros((n,)+jnp.shape(x),dtype=jnp.result_type(x,1.)),value_template)
    state=MonthlyLedger(bounds,totals,jnp.zeros(n),jnp.zeros(n,jnp.int32),bounds[0])
    return MonthlyStep(state,_bounds_valid(bounds))


def extend_monthly(initial, additional_bounds):
    """Append later month ends while preserving accepted history and the cursor."""
    ends = jnp.asarray(additional_bounds, dtype=initial.bounds.dtype)
    if ends.ndim != 1 or ends.size == 0:
        raise ValueError("provide later monthly endpoints")
    bounds = jnp.concatenate((initial.bounds, ends))

    def extend(values):
        return jnp.concatenate((values, jnp.zeros((ends.size,) + values.shape[1:], values.dtype)))

    return MonthlyStep(initial._replace(bounds=bounds, integrals=jax.tree.map(extend, initial.integrals),
        coverage=extend(initial.coverage), records=extend(initial.records)), _bounds_valid(bounds))


def accumulate_monthly(initial,start,stop,record_integrals,*,accepted):
    """Allocate actual accepted integrals by overlap, using a constant record mean.

    Inputs are integrated amounts, not rates or instantaneous endpoints.
    Splitting an interval crossing a bound uses its mean rate; hosts needing
    finer within-record allocation must provide finer accepted intervals.
    Gaps, duplicates, out-of-window and invalid/unaccepted records leave the
    entire ledger unchanged. The host must select this ledger with the same
    final record flag as its physical/vegetation/BGC checkpoint.
    """
    bounds=initial.bounds;n=bounds.size-1
    if jnp.ndim(start)!=0 or jnp.ndim(stop)!=0 or jnp.ndim(accepted)!=0:
        raise ValueError('monthly clock is pointwise; vmap independent members')
    def check(total,value):
        if jnp.shape(total)!=(n,)+jnp.shape(value):raise ValueError('preserve monthly value capacities')
        return jnp.all(jnp.isfinite(value))
    finite=jax.tree.leaves(jax.tree.map(check,initial.integrals,record_integrals))
    dt=stop-start
    valid=(_bounds_valid(bounds)&jnp.asarray(accepted,bool)&jnp.isfinite(start)&jnp.isfinite(stop)
        &(dt>0.)&(jnp.abs(start-initial.next_time)<1e-8)&(start>=bounds[0])&(stop<=bounds[-1])
        &jnp.all(jnp.stack(finite)))
    overlap=jnp.maximum(0.,jnp.minimum(stop,bounds[1:])-jnp.maximum(start,bounds[:-1]))
    weight=overlap/jnp.where(jnp.isfinite(dt)&(dt>0.),dt,1.)
    totals=jax.tree.map(lambda total,value:total+weight.reshape((n,)+(1,)*jnp.ndim(value))*
        jnp.where(jnp.isfinite(value),value,0.),initial.integrals,record_integrals)
    coverage=initial.coverage+overlap
    valid=valid&jnp.all(jnp.isfinite(coverage))&jnp.all(coverage<=jnp.diff(bounds)+1e-8)
    for leaf in jax.tree.leaves(totals):valid=valid&jnp.all(jnp.isfinite(leaf))
    candidate=MonthlyLedger(bounds,totals,coverage,initial.records+(overlap>0.).astype(jnp.int32),jnp.asarray(stop))
    return MonthlyStep(jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,initial),valid)


def monthly_means(ledger):
    """Return means and a completeness mask; uncovered months have NaN means."""
    complete=jnp.abs(ledger.coverage-jnp.diff(ledger.bounds))<1e-8
    def mean(total):
        shape=(ledger.coverage.size,)+(1,)*(total.ndim-1)
        return jnp.where(complete.reshape(shape),total/jnp.diff(ledger.bounds).reshape(shape),jnp.nan)
    return jax.tree.map(mean,ledger.integrals),complete
