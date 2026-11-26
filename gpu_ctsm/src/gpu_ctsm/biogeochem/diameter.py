"""Bounded source ForceDBH correction with differentiable accepted iterations."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .allometry import height_allometry,maximum_leaf_allometry,AllometricValue
from .woody_allometry import woody_allometry,AllocationTargets
from ..state.carbon import CohortPlantState


class DiameterCorrection(NamedTuple):
    diameter: jax.Array
    height: jax.Array
    increment: jax.Array
    target_mass: jax.Array
    remaining_excess: jax.Array
    iterations: jax.Array
    rejected_steps: jax.Array
    unresolved: jax.Array
    legacy_leaf_elongation_mismatch: jax.Array
    valid: jax.Array


def correct_diameter(diameter,actual_mass,height_parameters,leaf_parameters,woody_parameters,
        canopy_trim,crown_reduction,leaf_elongation,stem_elongation,*,woody,
        height_mode,leaf_mode,wood_mode,sapwood_mode=1,active=True):
    """Increase diameter only, using structure (woody) or total leaf (nonwoody).

    The source's 0.9 Newton step, overshoot halving, 1e-9 kgC tolerance and
    counter>200 failure are preserved. Nonwoody initial evaluation uses leaf
    elongation but trials use stem elongation, as in pinned ForceDBH. This
    quirk is explicit in the returned diagnostic. Zero-slope excess is
    unresolved/invalid even though the source silently exits its while loop.
    Reverse AD follows accepted finite iterations and fixed branch decisions.
    No biomass pools change and no new carbon is allocated by this correction.
    """
    m=jnp.asarray(active,bool)
    d,mass=jnp.broadcast_arrays(jnp.where(m,diameter,1.),jnp.where(m,actual_mass,0.))
    def curve(d,trial):
        if woody:
            return woody_allometry(d,height_parameters,leaf_parameters,woody_parameters,canopy_trim,
                crown_reduction,stem_elongation,height_mode=height_mode,leaf_mode=leaf_mode,
                wood_mode=wood_mode,sapwood_mode=sapwood_mode,active=m).structural
        h=height_allometry(d,height_parameters,mode=height_mode,active=m)
        b=maximum_leaf_allometry(d,h,leaf_parameters,mode=leaf_mode,active=m)
        trim=jnp.where(m,canopy_trim,1.);damage=jnp.where(m,crown_reduction,0.)
        elong=jnp.where(m,stem_elongation if trial else leaf_elongation,1.)
        scale=trim*(1.-damage)*elong
        valid=(b.valid&jnp.isfinite(scale)&jnp.isfinite(trim)&(trim>=0.)&(trim<=1.)
            &jnp.isfinite(damage)&(damage>=0.)&(damage<=1.)&jnp.isfinite(elong)&(elong>=0.)&(elong<=1.))
        return AllometricValue(b.value*scale,b.derivative*scale,valid)
    initial=curve(d,False)
    valid=(jnp.isfinite(d)&(d>0.)&jnp.isfinite(mass)&(mass>=0.)&initial.valid)
    zero=jnp.zeros_like(d,jnp.int32)
    def step(carry,_):
        current,value,slope,fraction,count,rejected,ok=carry
        run=m&ok&((mass-value)>1e-9)&(slope>0.)
        trial_d=current+jnp.where(run,fraction*(mass-value)/jnp.where(slope>0.,slope,1.),0.)
        trial=curve(trial_d,True)
        trial_ok=trial.valid&jnp.isfinite(trial.value)&jnp.isfinite(trial.derivative)&jnp.isfinite(trial_d)
        overshoot=trial.value>(mass+1e-9)
        accept=run&trial_ok&~overshoot
        return (jnp.where(accept,trial_d,current),jnp.where(accept,trial.value,value),
            jnp.where(accept,trial.derivative,slope),jnp.where(run,jnp.where(overshoot,fraction*.5,.9),fraction),
            count+run.astype(jnp.int32),rejected+(run&overshoot).astype(jnp.int32),ok&(~run|trial_ok)),None
    (final,value,slope,fraction,count,rejected,ok),_=jax.lax.scan(step,
        (d,initial.value,initial.derivative,jnp.full_like(d,.9),zero,zero,valid),None,length=201)
    excess=mass-value
    unresolved=m&(excess>1e-9)
    h=height_allometry(final,height_parameters,mode=height_mode,active=m)
    valid=ok&h.valid&~unresolved&(count<=200)
    mismatch=(not woody)&m&(jnp.asarray(leaf_elongation)!=jnp.asarray(stem_elongation))
    return DiameterCorrection(jnp.where(m,final,0.),h.value,jnp.where(m,final-d,0.),
        jnp.where(m,value,0.),jnp.where(m,excess,0.),count,rejected,unresolved,mismatch,valid)


class PreparedAllocation(NamedTuple):
    state: CohortPlantState  # with unchanged carbon, corrected diameter
    targets: AllocationTargets  # at the corrected diameter
    correction: DiameterCorrection
    valid: jax.Array


def prepare_allometric_allocation(state,height_parameters,leaf_parameters,woody_parameters,
        canopy_trim,crown_reduction,leaf_elongation,root_elongation,stem_elongation,
        leaf_to_root,storage_cushion,*,woody,height_mode,leaf_mode,wood_mode,
        sapwood_mode=1,root_mode=1,storage_mode=1,active=True):
    """After turnover/aging: correct diameter, then recompute PARTEH targets.

    Bind parameters/static modes in a closure and pass it as the daily stage's
    prepare_allocation callback. This preserves EDMain's correction-before-
    allocation ordering. No pools or daily buffers are consumed here.
    """
    from .allometry import allometric_targets
    from .woody_allometry import allocation_targets
    actual=state.carbon.structural if woody else jnp.sum(state.carbon.leaf,axis=-1)
    correction=correct_diameter(state.diameter,actual,height_parameters,leaf_parameters,
        woody_parameters,canopy_trim,crown_reduction,leaf_elongation,stem_elongation,
        woody=woody,height_mode=height_mode,leaf_mode=leaf_mode,wood_mode=wood_mode,
        sapwood_mode=sapwood_mode,active=active)
    lr=allometric_targets(correction.diameter,height_parameters,leaf_parameters,canopy_trim,
        crown_reduction,leaf_elongation,root_elongation,leaf_to_root,storage_cushion,
        height_mode=height_mode,leaf_mode=leaf_mode,root_mode=root_mode,storage_mode=storage_mode,active=active)
    wood=woody_allometry(correction.diameter,height_parameters,leaf_parameters,woody_parameters,
        canopy_trim,crown_reduction,stem_elongation,height_mode=height_mode,leaf_mode=leaf_mode,
        wood_mode=wood_mode,sapwood_mode=sapwood_mode,active=active)
    targets=allocation_targets(lr,wood)
    return PreparedAllocation(state._replace(diameter=correction.diameter),targets,correction,correction.valid&targets.valid)
