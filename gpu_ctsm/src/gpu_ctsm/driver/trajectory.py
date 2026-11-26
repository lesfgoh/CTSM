"""Rematerialized accepted-record trajectories with compact diagnostics."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class Trajectory(NamedTuple):
    checkpoint: object
    receipts: object  # time-major compact caller-defined journal PyTree
    accepted: jax.Array
    valid: jax.Array
    first_failure: jax.Array  # zero-based record index, -1 on success


def integrate_records(initial,records,advance,receipt,receipt_template,*,rematerialize=True):
    """Scan actual source records without retaining full physical proposals.

    advance(checkpoint, record) returns checkpoint and committed fields (e.g.
    SourceRecordStep). receipt(proposal) extracts only requested diagnostics.
    Each input leaf has the same leading time axis. A rejected transaction
    holds the last accepted checkpoint and stops later callbacks; its journals
    and all subsequent journals are zero. Caller must check valid before
    publishing monthly means or a cycle checkpoint. No parameter derivative
    is detached at the initial/final checkpoint or at a forcing-cycle boundary.

    Rematerialization trades recomputation for reverse-pass intermediate
    storage; it does not promise constant-memory full spin-up differentiation.
    Topology and adaptive decisions retain their component conditional AD.
    """
    leaves=jax.tree.leaves(records)
    if not leaves or any(jnp.ndim(x)<1 for x in leaves):
        raise ValueError('records require a leading time axis on every leaf')
    length=leaves[0].shape[0]
    if any(x.shape[0]!=length for x in leaves):raise ValueError('record time axes must match')
    zero=jax.tree.map(jnp.zeros_like,receipt_template)
    def step(carry,entry):
        state,valid,failure=carry
        index,record=entry
        def attempt(_):
            proposal=advance(state,record)
            accepted=jnp.asarray(proposal.committed,bool)
            if accepted.ndim!=0:raise ValueError('trajectory is pointwise; vmap independent members')
            selected=jax.tree.map(lambda new,old:jnp.where(accepted,new,old),proposal.checkpoint,state)
            journal=receipt(proposal)
            journal=jax.tree.map(lambda x,z:jnp.where(accepted,x,z),journal,zero)
            return selected,journal,accepted
        def stopped(_):return state,zero,jnp.asarray(False)
        selected,journal,accepted=jax.lax.cond(valid,attempt,stopped,operand=None)
        failure=jnp.where(valid&~accepted,index,failure)
        return (selected,valid&accepted,failure),(journal,accepted)
    body=jax.checkpoint(step) if rematerialize else step
    (state,valid,failure),(journals,accepted)=jax.lax.scan(body,
        (initial,jnp.asarray(True),jnp.asarray(-1,jnp.int32)),
        (jnp.arange(length,dtype=jnp.int32),records))
    return Trajectory(state,journals,accepted,valid,failure)
