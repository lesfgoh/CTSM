"""Native cohort termination decisions and immediate fragmenting-litter fate."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .cohorts import _capacity_check,cohort_inventory_valid
from ..biogeochem.litter import adjust_fuel_partition,LitterInput,litter_total,litter_valid
from ..biogeochem.turnover import active_pools,carbon_total
from ..state.litter import FragmentingLitter


class TerminationDecision(NamedTuple):
    terminate: object
    kind: object  # native cstarv=1, canopy-level=2, number-density=3, retained=0
    valid: object


def termination_decision(plants,number,isnew,canopy_layer,patch_area,*,level,nclmax,active=True):
    """Native level 1/2/3 tests and their source-order diagnostic precedence."""
    if level not in (1,2,3):raise ValueError('native termination level must be 1, 2 or 3')
    if jnp.ndim(patch_area)!=0 or jnp.ndim(nclmax)!=0:raise ValueError('pointwise patch area and canopy capacity required')
    m=jnp.asarray(active,bool);p=active_pools(plants.carbon,m)
    n=jnp.where(m,number,0.);d=jnp.where(m,plants.diameter,1.)
    leaf=jnp.sum(p.leaf,axis=-1);kind=jnp.zeros_like(n,dtype=jnp.int32)
    if level==1:kind=jnp.where(n<1e-12,3,kind)
    if level==2:
        eligible=~jnp.asarray(isnew,bool)
        density=(n/jnp.where(patch_area>0.,patch_area,1.)<=1e-7)|(n<=1e-7*.01)|((d<1e-5)&(p.storage<0.))
        kind=jnp.where(eligible&density,3,kind)
        depleted=((p.sapwood+leaf+p.fine_root)<1e-10)|(p.storage<1e-10)
        total=p.structural+p.sapwood+leaf+p.fine_root+p.storage
        kind=jnp.where(eligible&(depleted|(total<0.)),1,kind)
    if level==3:kind=jnp.where(jnp.asarray(canopy_layer)>nclmax,2,kind)
    kind=jnp.where(m,kind,0)
    valid=(jnp.isfinite(patch_area)&(patch_area>0.)&jnp.isfinite(nclmax)&(nclmax>=1)
        &(nclmax==jnp.floor(jnp.asarray(nclmax)))
        &jnp.all(jnp.where(m,jnp.isfinite(n)&(n>=0.)&jnp.isfinite(d)
            &jnp.isfinite(canopy_layer)&(jnp.asarray(canopy_layer)>=1)
            &(jnp.asarray(canopy_layer)==jnp.floor(jnp.asarray(canopy_layer))),True)))
    for value in p:valid=valid&jnp.all(jnp.isfinite(value))
    return TerminationDecision(kind!=0,kind,valid)


def cohort_to_litter(pools,number,diameter,patch_area,root_fraction,parameters,*,active=True):
    """Native SendCohortToLitter, including signed depleted organ balances.

    No storage-to-seed conversion occurs on termination. Unlike living-tissue
    turnover, source signed organ stocks are retained here. Acceptance checks
    the resulting complete litter stock, not a clipped positive addition.
    """
    m=jnp.asarray(active,bool);p=active_pools(pools,m)
    density=jnp.where(m,number,0.)/jnp.where(patch_area>0.,patch_area,1.)
    diameter=jnp.where(m,diameter,10.);root=jnp.where(m[...,None],root_fraction,0.)
    q=parameters;woody=jnp.asarray(q.woody,bool)
    agb=jnp.where(m,q.aboveground_fraction,1.)
    leafchem=jnp.where(m[...,None],q.leaf_chemistry,jnp.array([1.,0.,0.]))
    rootchem=jnp.where(m[...,None],q.root_chemistry,jnp.array([1.,0.,0.]))
    fuel=jnp.where(m[...,None],q.fuel_fraction,jnp.array([1.,0.,0.,0.]))
    partition=adjust_fuel_partition(diameter,fuel)
    stem=p.structural+p.sapwood
    leaf=jnp.sum(p.leaf,axis=-1)+p.reproduction+jnp.where(woody,0.,stem)
    wood=jnp.where(woody,stem,0.)[...,None]*density[...,None]*partition.fractions
    below=wood*(1.-agb[...,None])
    output=FragmentingLitter(jnp.sum(wood*agb[...,None],axis=-2),
        jnp.sum(below[...,None]*root[...,None,:],axis=-3),
        jnp.sum(leaf[...,None]*density[...,None]*leafchem,axis=-2),
        jnp.sum(((p.fine_root+p.storage)*density)[...,None,None]*rootchem[..., :,None]*root[...,None,:],axis=-3))
    source=jnp.sum(carbon_total(p)*density,axis=-1);residual=litter_total(output)-source
    valid=(jnp.isfinite(patch_area)&(patch_area>0.)&jnp.all(jnp.isfinite(density)&(density>=0.))
        &jnp.all(partition.valid)&jnp.all(jnp.isfinite(agb)&(agb>=0.)&(agb<=1.))
        &jnp.all(jnp.isfinite(root)&(root>=0.))&jnp.all(jnp.where(m,jnp.abs(jnp.sum(root,axis=-1)-1.)<1e-10,True))
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    for value in (*p,*output):valid=valid&jnp.all(jnp.isfinite(value))
    for chemistry in (leafchem,rootchem):
        valid=valid&jnp.all(jnp.isfinite(chemistry)&(chemistry>=0.))&jnp.all(jnp.abs(jnp.sum(chemistry,axis=-1)-1.)<1e-10)
    return LitterInput(output,source,residual,valid)


class CohortTermination(NamedTuple):
    inventory: object
    litter: object
    decision: TerminationDecision
    addition: LitterInput
    source_index: object  # compact survivor -> original slot, -1 for inactive
    removed_number: object  # input-slot individuals, for source mortality diagnostics
    carbon_residual: object
    valid: object


def terminate_cohorts(initial,litter,root_fraction,tissue_parameters,patch_area,*,level,nclmax,pft_capacity):
    """Remove native-flagged cohorts and add their complete mass immediately.

    Source SeedUpdate has already happened; this transfer bypasses outgoing
    fragmentation and seed release. Compact all memories with surviving rows.
    Failures restore both inventory and litter. Hydraulics is not selected.
    """
    capacity=_capacity_check(initial)
    decision=termination_decision(initial.plants,initial.number,initial.isnew,initial.canopy_layer,
        patch_area,level=level,nclmax=nclmax,active=initial.active)
    addition=cohort_to_litter(initial.plants.carbon,initial.number,initial.plants.diameter,
        patch_area,root_fraction,tissue_parameters,active=decision.terminate)
    proposed_litter=jax.tree.map(jnp.add,litter,addition.pools)
    survive=initial.active&~decision.terminate;count=jnp.sum(survive)
    index=jnp.nonzero(survive,size=capacity,fill_value=0)[0];m=jnp.arange(capacity)<count
    def compact(value):
        selected=value[index];mask=m.reshape((capacity,)+(1,)*(selected.ndim-1))
        return jnp.where(mask,selected,jnp.zeros_like(selected))
    proposed=jax.tree.map(compact,initial)
    proposed=proposed._replace(active=m,pft=jnp.where(m,proposed.pft,-1))
    carbon=lambda x:jnp.sum(carbon_total(active_pools(x.plants.carbon,x.active))*jnp.where(x.active,x.number,0.))
    residual=(carbon(proposed)-carbon(initial))/jnp.where(patch_area>0.,patch_area,1.)+litter_total(proposed_litter)-litter_total(litter)
    valid=(decision.valid&addition.valid&litter_valid(litter)&litter_valid(proposed_litter)
        &jnp.all(jnp.where(initial.active,(initial.pft>=0)&(initial.pft<pft_capacity),True))
        &cohort_inventory_valid(proposed,pft_capacity,allow_depleted=level==1)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed,initial)
    selected_litter=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed_litter,litter)
    return CohortTermination(selected,selected_litter,decision,addition,jnp.where(valid&m,index,-1),
        jnp.where(valid&decision.terminate,initial.number,0.),residual,valid)
