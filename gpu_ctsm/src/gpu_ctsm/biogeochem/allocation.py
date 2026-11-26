"""Staged source PARTEH carbon-only allocation operators."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.carbon import CohortCarbonPools
from .turnover import active_pools,carbon_total,pools_valid


class StorageAllocation(NamedTuple):
    storage: jax.Array
    remaining: jax.Array
    transfer: jax.Array
    residual: jax.Array
    valid: jax.Array


def allocate_storage(storage,target,carbon_balance):
    """PARTEH phase-1 section IV, AFTER priority leaf/fine-root replacement.

    target is the caller's already updated allometric target. It must be
    positive on the surplus branch; zero is allowed when paying a deficit,
    where the source does not use the target.
    This staged operator is not the entire daily allocation. An unaffordable
    deficit invalidates the proposal instead of silently borrowing carbon.
    """
    store,target,balance=jnp.broadcast_arrays(storage,target,carbon_balance)
    ratio=jnp.where(store<target,jnp.maximum(0.,store/jnp.where(target>0.,target,1.)),1.)
    transfer=jnp.where(balance<0.,balance,jnp.minimum(jnp.maximum(target-store,0.),
        balance*jnp.maximum(jnp.exp(-ratio**4)-jnp.exp(-1.),0.)))
    new=store+transfer;remaining=balance-transfer
    residual=new+remaining-store-balance
    valid=(jnp.isfinite(store)&(store>=0.)&jnp.isfinite(target)&(target>=0.)&((balance<0.)|(target>0.))
        &jnp.isfinite(balance)&jnp.isfinite(new)&(new>=0.)&jnp.isfinite(remaining)&(remaining>=0.)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-12))
    return StorageAllocation(new,remaining,transfer,residual,valid)


class PriorityRepair(NamedTuple):
    pools: CohortCarbonPools
    remaining: jax.Array  # can be negative; storage payment follows
    leaf_allocation: jax.Array
    root_allocation: jax.Array
    unmet: jax.Array  # source-allowed partial replacement, explicit diagnostic
    residual: jax.Array
    valid: jax.Array


def priority_repair(pools,leaf_turnover,root_turnover,priority,carbon_balance,*,
        deciduous=False,hydraulic_dormant=False,active=True):
    """DailyPRTAllometricCarbon phase 1 section III, before storage payment."""
    m=jnp.asarray(active,bool);p=active_pools(pools,m)
    lt,rt,pr,b=jnp.broadcast_arrays(*(jnp.where(m,x,0.) for x in
        (leaf_turnover,root_turnover,priority,carbon_balance)))
    dormant=jnp.asarray(hydraulic_dormant,bool)&m;decid=jnp.asarray(deciduous,bool)&m
    leaf=jnp.where(dormant|decid,0.,jnp.maximum(pr*lt,0.))
    root=jnp.where(dormant,0.,jnp.maximum(pr*rt,0.))
    demand=leaf+root
    available=p.storage+b
    exhausted=(demand>1e-30)&(available>=0.)&(available<=demand)
    factor=jnp.where(demand>1e-30,jnp.where(available>demand,1.,
        jnp.where(available>=0.,available/jnp.where(demand>1e-30,demand,1.),0.)),0.)
    lf=leaf*factor;rf=root*factor
    new=p._replace(leaf=p.leaf.at[...,0].add(lf),fine_root=p.fine_root+rf)
    remaining=b-(lf+rf)
    # A source-capped payment exhausts storage exactly. Subtracting rounded
    # component fluxes can otherwise leave a tiny negative pool at that bound.
    # Keep source component fluxes and expose their ULP residual in the ledger.
    remaining=jnp.where(exhausted,-p.storage,remaining)
    residual=carbon_total(new)-carbon_total(p)+remaining-b
    valid=(pools_valid(p)&pools_valid(new)&jnp.isfinite(lt)&(lt>=0.)&jnp.isfinite(rt)&(rt>=0.)
        &jnp.isfinite(pr)&(pr>=0.)&jnp.isfinite(b)&~(dormant&~decid)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return PriorityRepair(new,remaining,lf,rf,demand-lf-rf,residual,valid)


class PhaseOneAllocation(NamedTuple):
    pools: CohortCarbonPools
    remaining: jax.Array  # retained explicitly for phases 2/3
    repair: PriorityRepair
    storage: StorageAllocation
    residual: jax.Array
    valid: jax.Array


def allocate_phase_one(pools,leaf_turnover,root_turnover,priority,storage_target,carbon_balance,*,
        deciduous=False,hydraulic_dormant=False,active=True):
    """Source phase-1 priority repair then storage; does not perform later growth."""
    m=jnp.asarray(active,bool);p=active_pools(pools,m)
    balance=jnp.where(m,carbon_balance,0.)
    target=jnp.where(m,storage_target,1.)
    target=target+jnp.where(jnp.asarray(hydraulic_dormant)&m,jnp.maximum(balance,0.),0.)
    repair=priority_repair(p,leaf_turnover,root_turnover,priority,balance,
        deciduous=deciduous,hydraulic_dormant=hydraulic_dormant,active=m)
    paid=allocate_storage(repair.pools.storage,target,repair.remaining)
    new=repair.pools._replace(storage=paid.storage)
    residual=carbon_total(new)-carbon_total(p)+paid.remaining-balance
    valid=(repair.valid&paid.valid&pools_valid(new)&jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return PhaseOneAllocation(new,paid.remaining,repair,paid,residual,valid)


class PhaseTwoAllocation(NamedTuple):
    pools: CohortCarbonPools
    remaining: jax.Array  # phase-three stature/reproduction input
    allocated: CohortCarbonPools
    residual: jax.Array
    valid: jax.Array


def allocate_phase_two(pools,targets,carbon_balance,*,hydraulic_dormant=False,active=True):
    """Source sections V–VII: leaf/root, live pools, then structure, upward only.

    No pool is pulled down to allometry. A limited payment exhausts the
    balance exactly, with component rounding exposed by the mass residual.
    Dormant target overrides are recomputed using this phase's incoming
    balance, matching the separate DailyPRT call.
    """
    m=jnp.asarray(active,bool);old=active_pools(pools,m)
    b=jnp.where(m,carbon_balance,0.)
    dormant=jnp.asarray(hydraulic_dormant,bool)&m
    leaf,root,sap,structure,store=(jnp.where(m,x,0.) for x in
        (targets.leaf,targets.fine_root,targets.sapwood,targets.structural,targets.storage))
    leaf,root,sap,structure=(jnp.where(dormant,0.,x) for x in (leaf,root,sap,structure))
    store=store+jnp.where(dormant,jnp.maximum(b,0.),0.)
    def fill(p,b,live):
        dl=jnp.maximum(leaf-jnp.sum(p.leaf,axis=-1),0.)
        dr=jnp.maximum(root-p.fine_root,0.)
        ds=jnp.maximum(sap-p.sapwood,0.) if live else jnp.zeros_like(dl)
        dt=jnp.maximum(store-p.storage,0.) if live else jnp.zeros_like(dl)
        total=dl+dr+ds+dt
        use=(b>1e-30)&(total>1e-30)
        exhausted=use&(b<=total)
        factor=jnp.where(use,jnp.where(b<=total,b/jnp.where(total>1e-30,total,1.),1.),0.)
        lf,rf,sf,tf=(x*factor for x in (dl,dr,ds,dt))
        new=p._replace(leaf=p.leaf.at[...,0].add(lf),fine_root=p.fine_root+rf,
            sapwood=p.sapwood+sf,storage=p.storage+tf)
        remaining=jnp.where(exhausted,0.,b-(lf+rf+sf+tf))
        return new,remaining
    first,b=fill(old,b,False)
    live,b=fill(first,b,True)
    deficit=jnp.maximum(structure-live.structural,0.)
    use=(b>1e-30)&(deficit>0.)
    transfer=jnp.where(use,jnp.minimum(b,deficit),0.)
    remaining=jnp.where(use&(b<=deficit),0.,b-transfer)
    final=live._replace(structural=live.structural+transfer)
    allocated=CohortCarbonPools(*(a-o for a,o in zip(final,old)))
    initial=jnp.where(m,carbon_balance,0.)
    residual=carbon_total(final)-carbon_total(old)+remaining-initial
    valid=(pools_valid(old)&pools_valid(final)&pools_valid(allocated)
        &jnp.isfinite(initial)&(initial>=0.)&jnp.where(m,targets.valid,True)
        &jnp.isfinite(remaining)&(remaining>=0.)&jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    for target in (leaf,root,sap,structure,store):valid &= jnp.isfinite(target)&(target>=0.)
    return PhaseTwoAllocation(final,remaining,allocated,residual,valid)
