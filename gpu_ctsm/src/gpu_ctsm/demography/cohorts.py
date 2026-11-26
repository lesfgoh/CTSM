"""Fixed-capacity C12 cohort inventory and atomic native-ordered insertion."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.carbon import CohortCarbonPools,CohortPlantState,DailyCarbonState
from ..state.phenology import CohortPhenologyState
from ..biogeochem.fates_gas_boundary import cold_respiration_hold,respiration_hold_valid
from ..biogeochem.turnover import active_pools,pools_valid,carbon_total


class CohortMemories(NamedTuple):
    respiration: object  # FatesRespirationHold; new source unknowns use initialized=False
    carbon: DailyCarbonState
    conductance: object  # source g_sb_laweight, zero on creation
    year_net_uptake: object  # cohort,canopy leaf layer; source new sentinel is 999
    net_allocation: CohortCarbonPools  # signed per-individual PARTEH receipt
    extra: object = None  # all additional cohort-indexed host fields, never silently reset


class CohortInventory(NamedTuple):
    plants: CohortPlantState
    number: object  # individuals
    age: object  # years
    height: object  # m
    pft: object  # zero-based
    canopy_layer: object  # native one-based
    canopy_trim: object
    crown_damage: object  # native one-based damage class
    leaf_to_root_ratio: object  # port stores leaf/root from the PFT trait, not the patch recruit ratio
    active: object
    isnew: object
    memory: CohortMemories


def empty_cohort_inventory(capacity,leaf_age_capacity,uptake_layers,*,extra=None):
    """Allocate inactive numeric payloads; this is not biological cold start."""
    if any(not isinstance(n,int) or n<1 for n in (capacity,leaf_age_capacity,uptake_layers)):
        raise ValueError('positive static cohort/leaf capacities required')
    z=jnp.zeros(capacity);i=jnp.zeros(capacity,jnp.int32);mask=jnp.zeros(capacity,bool)
    pools=CohortCarbonPools(jnp.zeros((capacity,leaf_age_capacity)),z,z,z,z,z)
    phenology=CohortPhenologyState(i,z,z,z)
    memory=CohortMemories(cold_respiration_hold(capacity),DailyCarbonState(z,z,z,z),z,
        jnp.zeros((capacity,uptake_layers)),pools,extra)
    return CohortInventory(CohortPlantState(z,pools,phenology),z,z,z,i-1,i,z,i,z,mask,mask,memory)


def _capacity_check(inventory):
    capacity=inventory.active.size
    if inventory.active.shape!=(capacity,) or capacity<1 or inventory.plants.phenology is None:
        raise ValueError('explicit one-dimensional active cohort inventory and phenology required')
    for leaf in jax.tree.leaves(inventory):
        if jnp.ndim(leaf)<1 or jnp.shape(leaf)[0]!=capacity:
            raise ValueError('every cohort field and extra memory must preserve the leading capacity')
    if inventory.plants.carbon.leaf.ndim!=2 or inventory.memory.year_net_uptake.ndim!=2:
        raise ValueError('explicit leaf-age and canopy-layer memory axes required')
    if not jnp.issubdtype(inventory.pft.dtype,jnp.integer):raise ValueError('integer cohort PFT indices required')
    if inventory.active.dtype!=jnp.bool_ or inventory.isnew.dtype!=jnp.bool_:raise ValueError('boolean cohort masks required')
    return capacity


def cohort_inventory_valid(inventory,pft_capacity,*,require_order=True,allow_zero_number=False,allow_depleted=False):
    """Check represented C12 fields, sanitizing inactive physical payloads."""
    _capacity_check(inventory);s=inventory;m=s.active
    pools=active_pools(s.plants.carbon,m)
    valid=jnp.asarray(True)
    if allow_depleted:
        for value in pools:valid=valid&jnp.all(jnp.isfinite(value))
    else:valid=jnp.all(pools_valid(pools))
    valid=valid&jnp.all(jnp.where(m,(s.pft>=0)&(s.pft<pft_capacity),True))
    for value in (s.plants.diameter,s.height,s.leaf_to_root_ratio):
        valid=valid&jnp.all(jnp.where(m,jnp.isfinite(value)&(value>0.),True))
    valid=valid&jnp.all(jnp.where(m,jnp.isfinite(s.number)&((s.number>=0.) if allow_zero_number else (s.number>0.)),True))
    valid=valid&jnp.all(jnp.where(m,jnp.isfinite(s.age)&(s.age>=0.)
        &jnp.isfinite(s.canopy_trim)&(s.canopy_trim>=0.)&(s.canopy_trim<=1.)
        &(s.canopy_layer>=1)&(s.canopy_layer==jnp.floor(s.canopy_layer))
        &(s.crown_damage>=1)&(s.crown_damage==jnp.floor(s.crown_damage)),True))
    p=s.plants.phenology
    valid=valid&jnp.all(jnp.where(m,jnp.isin(p.status,jnp.array([1,2,3])),True))
    for value in p[1:]:valid=valid&jnp.all(jnp.where(m,jnp.isfinite(value)&(value>=0.)&(value<=1.),True))
    hold=s.memory.respiration._replace(initialized=s.memory.respiration.initialized&m)
    valid=valid&respiration_hold_valid(hold)
    # Unknown holds are native for new cohorts only.
    valid=valid&jnp.all(jnp.where(m&~s.isnew,s.memory.respiration.initialized,True))
    for value in s.memory.carbon:
        valid=valid&jnp.all(jnp.where(m,jnp.isfinite(value)&(value>=0.),True))
    valid=valid&jnp.all(jnp.where(m,jnp.isfinite(s.memory.conductance)&(s.memory.conductance>=0.),True))
    for value in (s.memory.year_net_uptake,*s.memory.net_allocation):
        mask=m.reshape((m.size,)+(1,)*(value.ndim-1))
        valid=valid&jnp.all(jnp.where(mask,jnp.isfinite(value),True))
    # Source linked lists are tallest-to-shortest; holes are allowed in arrays.
    def ordered(previous,row):
        active,height=row
        return jnp.where(active,height,previous),~active|(height<=previous)
    _,order=jax.lax.scan(ordered,jnp.asarray(jnp.inf),(m,s.height))
    return valid&(jnp.all(order) if require_order else True)


def _native_recruit_order(old_active,new_active,heights):
    """Native pointer-list insertions, including temporarily unsorted growth.

    List is represented tallest to shortest. Native interior search starts
    at the shortest end; endpoint tests happen first. Do not replace this
    with sorting old+new by height: crossed old cohorts can change tie order.
    """
    capacity=old_active.size;n=new_active.size;size=capacity+n
    old=jnp.nonzero(old_active,size=capacity,fill_value=-1)[0]
    slots=jnp.concatenate((old,jnp.full(n,-1,jnp.int32)))
    count=jnp.sum(old_active).astype(jnp.int32);positions=jnp.arange(size)
    def insert(carry,i):
        order,count,valid=carry
        current=heights[jnp.clip(order,0,size-1)];h=heights[capacity+i]
        lower=current;upper=current[jnp.maximum(positions-1,0)]
        interior=(positions>=1)&(positions<count)&(h>=lower)&(h<upper)
        point=jnp.max(jnp.where(interior,positions,-1))
        shortest=current[jnp.clip(count-1,0,size-1)]
        point=jnp.where(count==0,0,jnp.where(h<shortest,count,jnp.where(h>=current[0],0,point)))
        ok=point>=0
        moved=order[jnp.maximum(positions-1,0)]
        candidate=jnp.where(positions==point,capacity+i,jnp.where((positions>point)&(positions<=count),moved,order))
        take=new_active[i]&ok
        return (jnp.where(take,candidate,order),count+take.astype(jnp.int32),valid&(~new_active[i]|ok)),None
    (order,count,valid),_=jax.lax.scan(insert,(slots,count,jnp.asarray(True)),jnp.arange(n))
    # EDMain's subsequent SortCohorts is stable in current tallest-to-shortest
    # tie order, because it reinserts from shortest to tallest.
    active=positions<count
    key=jnp.where(active,-heights[jnp.clip(order,0,size-1)],jnp.inf)
    permutation=jnp.argsort(key,stable=True)
    return order[permutation],valid


def recruit_cohort_inventory(recruitment,height,canopy_layer,pft_leaf_to_root,uptake_layers,*,extra=None):
    """Selected native Create/ZeroValues fields for default C12 candidates."""
    n=recruitment.number.size
    if not jnp.issubdtype(jnp.asarray(canopy_layer).dtype,jnp.integer):raise ValueError('integer native canopy layer required')
    result=empty_cohort_inventory(n,recruitment.plants.carbon.leaf.shape[-1],uptake_layers,extra=extra)
    active=recruitment.active
    vector=lambda x:jnp.broadcast_to(jnp.asarray(x),(n,))
    # Creation is in ascending PFT order. InsertCohort resolves height ties.
    return result._replace(plants=recruitment.plants,number=recruitment.number,height=vector(height),
        pft=jnp.arange(n,dtype=jnp.int32),canopy_layer=vector(canopy_layer),canopy_trim=jnp.full(n,.8),
        crown_damage=jnp.ones(n,jnp.int32),leaf_to_root_ratio=vector(pft_leaf_to_root),
        active=active,isnew=active,memory=result.memory._replace(
            year_net_uptake=jnp.full((n,uptake_layers),999.)))


class CohortInsertion(NamedTuple):
    inventory: CohortInventory
    seeds: object
    source_index: object  # output -> old-then-PFT candidate concatenation, -1 for inactive
    inserted: object
    overflow: object
    carbon_residual: object  # kgC/site m2
    number_residual: object  # individuals
    valid: object


def insert_recruits(initial,seeds_before,recruitment,height,canopy_layer,pft_leaf_to_root,
        patch_area,*,extra=None):
    """Capacity-checked native InsertCohort order with whole seed rollback.

    Caller provides the PRE-withdrawal seed bank and candidate budget. Every
    cohort-indexed host field must be in inventory.memory.extra when not in
    the represented C12 fields. An initialized extra PyTree needs explicit
    candidate values with the same structure and trailing capacities.
    Overflow rejects the entire update, never accepting a truncated prefix.
    Topology/order/masks are discrete; physical-value AD is conditional on them.
    """
    capacity=_capacity_check(initial);n=recruitment.number.size
    new=recruit_cohort_inventory(recruitment,height,canopy_layer,pft_leaf_to_root,
        initial.memory.year_net_uptake.shape[-1],extra=extra)
    _capacity_check(new)
    if jax.tree.structure(initial)!=jax.tree.structure(new):raise ValueError('preserve complete cohort memory structure')
    for old,value in zip(jax.tree.leaves(initial),jax.tree.leaves(new)):
        if old.shape[1:]!=value.shape[1:]:raise ValueError('matching trailing cohort memory capacities required')
    for old,value in zip(jax.tree.leaves(initial.memory.extra),jax.tree.leaves(new.memory.extra)):
        if old.dtype!=value.dtype:raise ValueError('preserve additional host memory dtypes')
    # Source integer fields can arrive as JAX default int64; the persistent
    # inventory owns their storage dtype, including on a rejected proposal.
    new=jax.tree.map(lambda old,value:value.astype(old.dtype),initial,new)
    if any(x.shape!=(1,n) for x in (*seeds_before,*recruitment.seeds)):
        raise ValueError('one complete patch/PFT seed bank required')
    combined=jax.tree.map(lambda a,b:jnp.concatenate((a,b),axis=0),initial,new)
    # Recruitment precedes SortCohorts in EDMain. Preserve the native linked
    # list sequence even when growth has temporarily crossed old heights.
    full_order,order_valid=_native_recruit_order(initial.active,new.active,combined.height)
    # Fill unused slots from otherwise inactive payloads, never duplicating an
    # active cohort. Their source_index remains -1 in the public receipt.
    used=jnp.any(full_order[:,None]==jnp.arange(capacity+n)[None,:],axis=0)
    unused=jnp.nonzero(~used,size=capacity+n,fill_value=0)[0]
    rank=jnp.cumsum(full_order<0)-1
    full_order=jnp.where(full_order<0,unused[jnp.maximum(rank,0)],full_order)
    order=full_order[:capacity]
    proposed=jax.tree.map(lambda x:x[order],combined)
    overflow=jnp.sum(initial.active)+jnp.sum(new.active)>capacity
    carbon=lambda x:jnp.sum(carbon_total(active_pools(x.plants.carbon,x.active))*jnp.where(x.active,x.number,0.))
    area=jnp.where(patch_area>0.,patch_area,1.)
    seed_delta=jnp.sum(recruitment.seeds.viable+recruitment.seeds.germinated-seeds_before.viable-seeds_before.germinated)
    residual=(carbon(proposed)-carbon(initial))/area+seed_delta
    number=(jnp.sum(jnp.where(proposed.active,proposed.number,0.))
        -jnp.sum(jnp.where(initial.active,initial.number,0.))-jnp.sum(jnp.where(new.active,new.number,0.)))
    # EDMain inserts recruits before level-1/2 termination. A zero-count or
    # signed depleted old cohort must reach those native consumers intact.
    valid=(recruitment.valid&~overflow&order_valid&cohort_inventory_valid(initial,n,require_order=False,
            allow_zero_number=True,allow_depleted=True)
        &cohort_inventory_valid(proposed,n,allow_zero_number=True,allow_depleted=True)
        &jnp.isfinite(patch_area)&(patch_area>0.)
        &jnp.all(jnp.isfinite(seeds_before.viable)&(seeds_before.viable>=0.))
        &jnp.all(jnp.isfinite(seeds_before.germinated)&(seeds_before.germinated>=0.))
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10)&jnp.isfinite(number)&(jnp.abs(number)<1e-10))
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed,initial)
    seeds=jax.tree.map(lambda a,b:jnp.where(valid,a,b),recruitment.seeds,seeds_before)
    index=jnp.where(valid&proposed.active,order,-1)
    return CohortInsertion(selected,seeds,index,jnp.where(valid,jnp.sum(new.active),0),overflow,residual,number,valid)
