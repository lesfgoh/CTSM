"""Pinned carbon-only PARTEH phase-three Euler growth and reproduction.

All model modes and max_attempts are static compilation choices. Leading
axes batch independent cohorts; the final internal axis follows source pools.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .allometry import HeightParameters,LeafParameters,height_allometry,maximum_leaf_allometry,leaf_root_targets
from .woody_allometry import WoodyParameters,woody_allometry
from .turnover import active_pools,pools_valid,carbon_total
from ..state.carbon import CohortCarbonPools,CohortPlantState


class GrowthAllometry(NamedTuple):
    height: HeightParameters
    leaf: LeafParameters
    woody: WoodyParameters
    canopy_trim: jax.Array
    crown_reduction: jax.Array
    leaf_elongation: jax.Array
    root_elongation: jax.Array
    stem_elongation: jax.Array
    root_to_leaf: jax.Array
    storage_cushion: jax.Array


class ReproductionParameters(NamedTuple):
    seed_allocation: jax.Array
    mature_allocation: jax.Array
    diameter_threshold: jax.Array  # cm; source switches at strictly greater
    logistic_slope: jax.Array  # source repro_alloc_a, per mm
    logistic_intercept: jax.Array  # source repro_alloc_b


class GrowthTargets(NamedTuple):
    mass: jax.Array  # leaf, fine root, sapwood, storage, structural; kgC/individual
    slope: jax.Array  # source diagnostics, including legacy grass slope
    valid: jax.Array


def growth_targets(diameter,p,*,height_mode,leaf_mode,wood_mode,sapwood_mode=1,
        root_mode=1,storage_mode=1,active=True):
    h=height_allometry(diameter,p.height,mode=height_mode,active=active)
    leaf=maximum_leaf_allometry(diameter,h,p.leaf,mode=leaf_mode,active=active)
    lr=leaf_root_targets(leaf,p.canopy_trim,p.crown_reduction,p.leaf_elongation,
        p.root_elongation,p.root_to_leaf,p.storage_cushion,root_mode=root_mode,
        storage_mode=storage_mode,active=active)
    # These wrappers are linear in blmax. Applying them to its source slope
    # preserves the pinned diagnostic, rather than substituting AD slopes.
    dlr=leaf_root_targets(leaf._replace(value=leaf.derivative),p.canopy_trim,
        p.crown_reduction,p.leaf_elongation,p.root_elongation,p.root_to_leaf,
        p.storage_cushion,root_mode=root_mode,storage_mode=storage_mode,active=active)
    w=woody_allometry(diameter,p.height,p.leaf,p.woody,p.canopy_trim,p.crown_reduction,
        p.stem_elongation,height_mode=height_mode,leaf_mode=leaf_mode,wood_mode=wood_mode,
        sapwood_mode=sapwood_mode,active=active)
    stack=lambda xs:jnp.stack(jnp.broadcast_arrays(*xs),axis=-1)
    mass=stack((lr.leaf,lr.fine_root,w.sapwood.value,lr.storage,w.structural.value))
    slope=stack((dlr.leaf,dlr.fine_root,w.sapwood.derivative,dlr.storage,w.structural.derivative))
    return GrowthTargets(mass,slope,lr.valid&w.valid&jnp.all(jnp.isfinite(slope),axis=-1))


def reproductive_fraction(diameter,maximum_diameter,p,*,regeneration_model=1,active=True):
    """Default threshold or TRS logistic schedule; preserves source 15 cm gap.

    At max-height diameter exactly 15 cm the pinned TRS branch is undefined.
    It is invalid here too. Stable sigmoid evaluates the same finite formula.
    """
    if regeneration_model not in (1,2,3):raise ValueError('regeneration model must be 1, 2 or 3 (static)')
    m=jnp.asarray(active,bool)
    d,cap,base,mature,threshold,a,b=jnp.broadcast_arrays(*(jnp.where(m,x,default) for x,default in
        [(diameter,1.),(maximum_diameter,30.),(p.seed_allocation,0.),(p.mature_allocation,0.),
         (p.diameter_threshold,10.),(p.logistic_slope,0.),(p.logistic_intercept,0.)]))
    default=(regeneration_model==1)|(cap<15.)
    fraction=jnp.where(default,base+jnp.where(d>threshold,mature,0.),
        base*jax.nn.sigmoid(b+a*d*10.))
    valid=(jnp.isfinite(d)&(d>0.)&jnp.isfinite(cap)&(cap>0.)
        &jnp.isfinite(base)&(base>=0.)&jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.)
        &jnp.where(default,jnp.isfinite(mature)&(mature>=0.)&jnp.isfinite(threshold),
            jnp.isfinite(a)&jnp.isfinite(b))&((regeneration_model==1)|(cap!=15.)))
    return jnp.where(m,fraction,0.),valid


def growth_derivatives(targets,grow,fraction):
    """AllomCGrowthDeriv in source order: six carbon rates then dbh rate.

    Structure always contributes, even if its mask is false. Source masks are
    fixed for the entire daily growth solve; above-target tissues wait until
    a later daily call before their growth mask can change.
    """
    weighted=jnp.where(grow,targets.slope,0.)
    weighted=weighted.at[...,4].set(targets.slope[...,4])
    # Match source summation order (structure first).
    total=targets.slope[...,4]
    for i in range(4):total=total+weighted[...,i]
    stopped=total<=jnp.finfo(total.dtype).tiny
    safe=jnp.where(stopped,1.,total)
    rate=weighted/safe[...,None]*(1.-fraction[...,None])
    rate=jnp.where(stopped[...,None],0.,rate)
    repro=jnp.where(stopped,1.,fraction)
    diameter=jnp.where(stopped,0.,(1.-fraction)/safe)
    return jnp.concatenate((rate[...,:4],repro[...,None],rate[...,4:],diameter[...,None]),axis=-1)


class PhaseThreeAllocation(NamedTuple):
    state: CohortPlantState
    remaining: jax.Array
    allocated: CohortCarbonPools
    grow: jax.Array  # five source tissue masks (not reproduction/dbh)
    attempts: jax.Array
    accepted_steps: jax.Array
    rejected_steps: jax.Array
    exhausted: jax.Array
    integration_remaining: jax.Array  # before source final flux normalization
    flux_adjustment: jax.Array
    residual: jax.Array
    valid: jax.Array


def allocate_phase_three(state,allometry,reproduction,carbon_balance,leaf_status,*,
        hydraulic_dormant=False,height_mode,leaf_mode,wood_mode,sapwood_mode=1,
        root_mode=1,storage_mode=1,regeneration_model=1,active=True,max_attempts=301):
    """Source phase 3: off/shedding storage, otherwise adaptive Euler growth.

    Default source limits: 1 kgC absolute allometry error, carbon remainder
    <1e-9 kgC and <=300 attempts. Attempt 301 is terminal failure in Fortran.
    Failed proposals remain invalid and cannot be committed. Tiny incoming
    balances <=1e-9 remain explicit. Reverse AD follows the accepted trials;
    it does not differentiate acceptance decisions or threshold times.
    """
    if max_attempts<1 or max_attempts>301:raise ValueError('max_attempts must be a static integer in 1..301')
    m=jnp.asarray(active,bool);old=active_pools(state.carbon,m)
    d,b,status=jnp.broadcast_arrays(jnp.where(m,state.diameter,1.),
        jnp.where(m,carbon_balance,0.),jnp.where(m,leaf_status,2))
    dormant=jnp.asarray(hydraulic_dormant,bool)&m
    modes=dict(height_mode=height_mode,leaf_mode=leaf_mode,wood_mode=wood_mode,
        sapwood_mode=sapwood_mode,root_mode=root_mode,storage_mode=storage_mode,active=m)
    targets=growth_targets(d,allometry,**modes)
    values=jnp.stack(jnp.broadcast_arrays(jnp.sum(old.leaf,axis=-1),old.fine_root,
        old.sapwood,old.storage,old.structural),axis=-1)
    off=(status==1)|(status==3)
    stash=jnp.where(off,b,0.)
    base=old._replace(storage=old.storage+stash)
    balance=b-stash
    target_mass=jnp.where(dormant[...,None],jnp.zeros_like(targets.mass),targets.mass)
    target_mass=target_mass.at[...,3].set(targets.mass[...,3]+jnp.where(dormant,jnp.maximum(b,0.),0.))
    eligible=m&(balance>1e-9)
    on_allometry=jnp.all(target_mass-values<=1e-9,axis=-1)
    grow=values-target_mass<=1e-9
    grow=grow.at[...,0].set(grow[...,0]&(status==2)&~dormant)
    grow=grow.at[...,1].set(grow[...,1]&~dormant)
    grow=grow.at[...,2].set(grow[...,2]&~dormant)
    grow=grow.at[...,4].set(grow[...,4]&~dormant)
    grow=jnp.where(eligible[...,None],grow,False)
    y=jnp.stack(jnp.broadcast_arrays(jnp.sum(base.leaf,axis=-1),base.fine_root,
        base.sapwood,base.storage,base.reproduction,base.structural,d),axis=-1)
    valid=(pools_valid(old)&pools_valid(base)&targets.valid&jnp.isfinite(d)&(d>0.)
        &jnp.isfinite(b)&(b>=0.)&jnp.isfinite(status)&((status==1)|(status==2)|(status==3))
        &(~dormant|off)&(~eligible|on_allometry))
    zero=jnp.zeros_like(d,jnp.int32)
    def step(carry,_):
        y,left,step_size,count,accepted,rejected,done,ok=carry
        run=eligible&~done&ok
        target=growth_targets(y[...,6],allometry,**modes)
        frac,frac_valid=reproductive_fraction(y[...,6],allometry.height.maximum_diameter,
            reproduction,regeneration_model=regeneration_model,active=m)
        rates=growth_derivatives(target,grow,frac)
        delta=jnp.minimum(left,step_size)
        trial=y+jnp.where(run,delta,0.)[...,None]*rates
        diagnosed=growth_targets(trial[...,6],allometry,**modes)
        tissue=trial[...,(0,1,2,3,5)]
        accurate=jnp.all(~grow|(jnp.abs(diagnosed.mass-tissue)<=1.),axis=-1)
        numeric=target.valid&diagnosed.valid&frac_valid&jnp.all(jnp.isfinite(trial),axis=-1)&jnp.all(trial[...,:6]>=0.,axis=-1)
        accept=run&numeric&accurate
        new_y=jnp.where(accept[...,None],trial,y)
        new_left=jnp.where(accept,left-delta,left)
        count=count+run.astype(jnp.int32)
        done=done|(accept&(new_left<1e-9)&(count<=300))
        return (new_y,new_left,jnp.where(run,jnp.where(accurate,delta,.5*delta),step_size),count,
            accepted+accept.astype(jnp.int32),rejected+(run&~accept).astype(jnp.int32),done,
            ok&(~run|numeric)&(count<=300)),None
    initial=(y,balance,balance,zero,zero,zero,~eligible,valid)
    (integrated,left,step_size,count,accepted,rejected,done,ok),_=jax.lax.scan(
        jax.checkpoint(step),initial,None,length=max_attempts)
    completed=eligible&done&ok
    flux=integrated[...,:6]-y[...,:6]
    total_flux=jnp.sum(flux,axis=-1)
    adjustment=jnp.where(completed,balance/jnp.where(total_flux>0.,total_flux,1.),1.)
    flux=jnp.where(completed[...,None],flux*adjustment[...,None],0.)
    final=base._replace(leaf=base.leaf.at[...,0].add(flux[...,0]),fine_root=base.fine_root+flux[...,1],
        sapwood=base.sapwood+flux[...,2],storage=base.storage+flux[...,3],
        reproduction=base.reproduction+flux[...,4],structural=base.structural+flux[...,5])
    # A completed funding payment has zero remainder; retain component rounding
    # in the explicit journal, as with phase-one/two funding bounds.
    remaining=jnp.where(completed,0.,balance)
    diameter=jnp.where(completed,integrated[...,6],d)
    allocated=CohortCarbonPools(*(new-prev for new,prev in zip(final,old)))
    residual=carbon_total(final)-carbon_total(old)+remaining-b
    exhausted=eligible&~done&(count>=max_attempts)
    valid=(ok&done&pools_valid(final)&pools_valid(allocated)&jnp.isfinite(residual)
        &(jnp.abs(residual)<1e-9)&(~completed|(total_flux>0.)))
    return PhaseThreeAllocation(state._replace(diameter=jnp.where(m,diameter,0.),carbon=final),remaining,allocated,grow&m[...,None],
        count,accepted,rejected,exhausted,left,adjustment,residual,valid)
