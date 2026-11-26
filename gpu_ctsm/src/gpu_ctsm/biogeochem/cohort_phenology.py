"""Source phenology_leafonoff decisions, deficits and sequential call plan."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.phenology import CohortPhenologyState
from ..state.carbon import CohortCarbonPools
from .turnover import active_pools,pools_valid
from .phenology_fluxes import PhenologyInputs,PhenologyEvent,apply_phenology


class CohortPhenologyParameters(NamedTuple):
    habit: jax.Array  # evergreen=1, cold hard=2, drought hard=3, drought semi=4
    woody: jax.Array
    cold_size_threshold: jax.Array
    root_drop_fraction: jax.Array
    stem_drop_fraction: jax.Array
    flush_fraction: jax.Array


class SitePhenologyDrivers(NamedTuple):
    cold_status: jax.Array  # nevercold=0, iscold=1, notcold=2
    drought_status: jax.Array  # timeoff=0, moistoff=1, moiston=2, timeon=3, pshed=4
    elongation: jax.Array  # site/PFT output, mapped onto cohorts by the host


class LeafOnOffPlan(NamedTuple):
    state: CohortPhenologyState
    flushing: jax.Array
    shedding: jax.Array
    targets: jax.Array  # leaf, root, sapwood, structural; source allometry callback
    deficits: jax.Array
    storage_fraction: jax.Array
    flush_fraction: jax.Array  # fraction of CURRENT storage at each sequential call
    drop_fraction: jax.Array
    flush_enabled: jax.Array
    woody: jax.Array
    valid: jax.Array


class CohortLeafOnOff(NamedTuple):
    plan: LeafOnOffPlan
    fluxes: object
    valid: jax.Array


def cohort_leaf_onoff(state,pools,diameter,parameters,site,target_function,*,active=True):
    """EDPhysiologyMod:phenology_leafonoff for the carbon-only pool layout.

    target_function(diameter,leaf,root,stem elongation,active=mask) supplies GrowthTargets
    (leaf,root,sapwood,storage,structural). Close over callback/static choices
    when JITing. Pass the active mask into allometry to sanitize inactive
    parameter payloads. Environmental temperature/moisture/date phenology supplies
    site drivers separately. The returned plan contains arrays only.

    All organ deficits enter the shared denominator even for woody plants,
    while woody plants flush/drop only leaf and root. Source fractions are
    applied to sequential remaining storage, not to a common mass snapshot.
    Status switches ON even when storage/deficit is too small to transfer.
    """
    p=parameters
    for name,value in [('cohort status',state.status),('leaf habit',p.habit),
            ('cold status',site.cold_status),('drought status',site.drought_status)]:
        if not jnp.issubdtype(jnp.asarray(value).dtype,jnp.integer):raise ValueError(f'{name} must be integer')
    batch=jnp.broadcast_shapes(pools.leaf.shape[:-1],*(jnp.shape(x) for x in pools[1:]),
        *(jnp.shape(x) for x in (state.status,diameter,*p,*site,active)))
    m=jnp.broadcast_to(jnp.asarray(active,bool),batch)
    def safe(value,default):return jnp.where(m,jnp.broadcast_to(value,batch),default)
    status=safe(state.status,2);habit=safe(p.habit,1)
    cold=safe(site.cold_status,2);drought=safe(site.drought_status,2)
    woody=safe(p.woody,False).astype(bool)
    d=safe(diameter,1.);threshold=safe(p.cold_size_threshold,0.)
    el=safe(site.elongation,0.);root_drop=safe(p.root_drop_fraction,0.);stem_drop=safe(p.stem_drop_fraction,0.)
    flush_param=safe(p.flush_fraction,0.)
    cold_habit=habit==2;stress=(habit==3)|(habit==4)
    flushing=m&((cold_habit&(cold==2)&(status==1))|
        (stress&((drought==2)|(drought==3))&((status==1)|(status==3))))
    shedding=m&((cold_habit&((cold==0)|(cold==1))&(status==2)&((d>threshold)|woody))|
        (stress&((drought==0)|(drought==1)|(drought==4))&((status==2)|(status==3))))
    er=1.-(1.-el)*root_drop;es=1.-(1.-el)*stem_drop
    target=target_function(d,el,er,es,active=m)
    if jnp.shape(target.mass)[-1:]!=(5,):raise ValueError('target callback must return five source growth masses')
    masses=jnp.where(m[...,None],target.mass,0.)
    targets=masses[...,jnp.array([0,1,2,4])]
    pool=CohortCarbonPools(jnp.broadcast_to(pools.leaf,batch+pools.leaf.shape[-1:]),
        *(jnp.broadcast_to(x,batch) for x in pools[1:]))
    pool=active_pools(pool,m)
    current=jnp.stack((jnp.sum(pool.leaf,axis=-1),pool.fine_root,pool.sapwood,pool.structural),axis=-1)
    have_storage=flushing&(pool.storage>1e-30)
    deficits=jnp.where(have_storage[...,None],jnp.maximum(0.,targets-current),0.)
    total=jnp.sum(deficits,axis=-1)
    store=jnp.where(have_storage,pool.storage,1.)
    storage_fraction=jnp.where(have_storage,jnp.minimum(flush_param*total/store,.9),0.)
    enabled=have_storage&(total>1e-30)
    fractions=jnp.where(enabled[...,None],storage_fraction[...,None]*deficits/
        jnp.where(total>1e-30,total,1.)[...,None],0.)
    drop=jnp.where(shedding[...,None],jnp.clip(1.-targets/jnp.maximum(current,1e-30),0.,1.),0.)
    new_status=jnp.where(shedding,jnp.where(el>0.,3,1),jnp.where(flushing,2,status))
    new_state=CohortPhenologyState(jnp.where(m,new_status,0),jnp.where(m,el,0.),
        jnp.where(m,er,0.),jnp.where(m,es,0.))
    valid=pools_valid(pool)&(status>=1)&(status<=3)&(habit>=1)&(habit<=4)
    valid=valid&jnp.where(cold_habit,(cold>=0)&(cold<=2),True)&jnp.where(stress,(drought>=0)&(drought<=4),True)
    for value in (el,root_drop,stem_drop):valid=valid&jnp.isfinite(value)&(value>=0.)&(value<=1.)
    valid=valid&jnp.isfinite(d)&(d>0.)&jnp.isfinite(threshold)&(threshold>=0.)&\
        jnp.isfinite(flush_param)&(flush_param>=0.)&jnp.where(m,target.valid,True)&\
        jnp.all(jnp.isfinite(masses)&(masses>=0.),axis=-1)&\
        jnp.all(jnp.isfinite(fractions)&(fractions>=0.)&(fractions<=1.),axis=-1)
    return LeafOnOffPlan(new_state,flushing,shedding,targets,deficits,storage_fraction,
        fractions,drop,enabled,woody,valid)


def leaf_onoff_inputs(plan):
    """Build static operation structure inside a compiled host or outside JIT."""
    organs=('leaf','fine_root','sapwood','structural')
    events=tuple(PhenologyEvent('flush',organ,plan.flush_fraction[...,i],
        plan.flush_enabled&(~plan.woody if i>=2 else True)) for i,organ in enumerate(organs))
    events+=tuple(PhenologyEvent('drop',organ,plan.drop_fraction[...,i],
        plan.shedding&(~plan.woody if i>=2 else True)) for i,organ in enumerate(organs))
    return PhenologyInputs(events,plan.woody)


def cohort_phenology_step(state,pools,diameter,parameters,site,target_function,*,active=True):
    """Prepare source status/elongation and pool changes as one pure proposal."""
    plan=cohort_leaf_onoff(state,pools,diameter,parameters,site,target_function,active=active)
    fluxes=apply_phenology(pools,leaf_onoff_inputs(plan),active=active)
    valid=plan.valid&fluxes.valid
    return CohortLeafOnOff(plan,fluxes._replace(valid=valid),valid)
