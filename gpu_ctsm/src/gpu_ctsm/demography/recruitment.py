"""Default C12 recruit construction from explicit germinated seed stocks."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.carbon import CohortCarbonPools,CohortPlantState
from ..state.phenology import CohortPhenologyState
from ..biogeochem.allometry import diameter_from_height
from ..biogeochem.growth import growth_targets
from ..biogeochem.turnover import carbon_total
from .seeds import DefaultSeedBank


class RecruitPhenology(NamedTuple):
    state: CohortPhenologyState
    valid: jax.Array


def recruit_phenology(leaf_habit,cold_status,elongation,root_drop,stem_drop,*,active=True):
    """Native seed-to-cohort initialization, not an established-cohort update."""
    m=jnp.asarray(active,bool);habit=jnp.asarray(leaf_habit)
    e=jnp.where(m,elongation,1.);rd=jnp.where(m,root_drop,0.);sd=jnp.where(m,stem_drop,0.)
    cold=(habit==2)&((jnp.asarray(cold_status)==0)|(jnp.asarray(cold_status)==1))
    drought=(habit==3)|(habit==4)
    leaf=jnp.where(cold,0.,jnp.where(drought,e,1.))
    root=jnp.where(cold,1.-rd,jnp.where(drought,1.-(1.-e)*rd,1.))
    stem=jnp.where(cold,1.-sd,jnp.where(drought,1.-(1.-e)*sd,1.))
    state=CohortPhenologyState(jnp.where(leaf>0.,2,1),leaf,root,stem)
    valid=jnp.isin(habit,jnp.array([1,2,3,4]))&jnp.isin(cold_status,jnp.array([0,1,2]))
    for value in (e,rd,sd):valid=valid&jnp.isfinite(value)&(value>=0.)&(value<=1.)
    return RecruitPhenology(state,jnp.where(m,valid,True))


class DefaultRecruitment(NamedTuple):
    seeds: DefaultSeedBank
    plants: CohortPlantState  # one fixed candidate slot per PFT
    number: jax.Array  # individuals/PFT, not density
    active: jax.Array
    target: object
    carbon_residual: jax.Array  # kgC/m2, per PFT
    valid: jax.Array


class RecruitmentBudget(NamedTuple):
    number: jax.Array
    remaining: jax.Array
    active: jax.Array
    valid: jax.Array


def recruitment_budget(germinated,cost,patch_area,*,use_pft=True):
    """Native default C12 count, strict creation threshold and seed debit."""
    stock=jnp.asarray(germinated);mass=jnp.asarray(cost)
    if stock.shape!=mass.shape:raise ValueError('matching per-PFT seed stocks and recruit costs required')
    use=jnp.broadcast_to(jnp.asarray(use_pft,bool),stock.shape)
    safe_mass=jnp.where(use&(mass>0.),mass,1.)
    number=jnp.minimum(1e20,patch_area*stock/safe_mass)
    active=use&(number>1e-12)
    number=jnp.where(active,number,0.)
    # Native withdrawal rounds the multiplication before subtracting from
    # seed_germ. A fused multiply-subtract in a larger host graph can invent
    # a negative residue when the separately rounded source debit equals the
    # stock. Preserve that evaluation boundary, without clipping the residue.
    debit=jax.lax.optimization_barrier(number/jnp.where(patch_area>0.,patch_area,1.)*jnp.where(use,mass,0.))
    remaining=stock-debit
    valid=(jnp.isfinite(patch_area)&(patch_area>0.)&jnp.all(jnp.isfinite(stock)&(stock>=0.))
        &jnp.all(jnp.where(use,jnp.isfinite(mass)&(mass>0.),True))
        &jnp.all(jnp.isfinite(number)&(number>=0.))&jnp.all(jnp.isfinite(remaining)&(remaining>=0.)))
    return RecruitmentBudget(number,remaining,active,valid)


def default_recruitment(seeds,patch_area,min_height,recruit_leaf_to_root,allometry,
        leaf_habit,cold_status,elongation,root_drop,stem_drop,*,leaf_age_capacity,
        height_mode,leaf_mode,wood_mode,sapwood_mode=1,root_mode=1,storage_mode=1,use_pft=True):
    """Native non-prescribed/default C12 branch, before cohort insertion.

    PFTs share static allometry modes; group other PFTs separately. Recruits
    are undamaged and use native init_recruit_trim=0.8. Patch recruit L2FR is
    explicit. Leaf mass enters the youngest age bin. The strict >1e-12 count
    threshold leaves tiny germinated mass in its stock. Candidate slots need
    later capacity-checked insertion; this is not a completed topology change.
    """
    if seeds.viable.ndim!=2 or seeds.viable.shape[0]!=1 or seeds.germinated.shape!=seeds.viable.shape:
        raise ValueError('one complete patch and PFT seed inventory required')
    if not isinstance(leaf_age_capacity,int) or leaf_age_capacity<1:raise ValueError('positive static leaf age capacity required')
    n=seeds.viable.shape[1];use=jnp.broadcast_to(jnp.asarray(use_pft,bool),(n,))
    if n<1:raise ValueError('positive fixed PFT capacity required')
    for value in (min_height,recruit_leaf_to_root,leaf_habit,elongation,root_drop,stem_drop):
        if jnp.shape(value)!=(n,):raise ValueError('explicit matching per-PFT recruit geometry/phenology required')
    phenology=recruit_phenology(leaf_habit,cold_status,elongation,root_drop,stem_drop,active=use)
    diameter=diameter_from_height(min_height,allometry.height,mode=height_mode,active=use)
    ratio=jnp.where(use,recruit_leaf_to_root,1.)
    p=allometry._replace(canopy_trim=.8,crown_reduction=0.,leaf_elongation=phenology.state.leaf_elongation,
        root_elongation=phenology.state.root_elongation,stem_elongation=phenology.state.stem_elongation,
        root_to_leaf=1./jnp.where(ratio>0.,ratio,1.))
    target=growth_targets(diameter.value,p,height_mode=height_mode,leaf_mode=leaf_mode,wood_mode=wood_mode,
        sapwood_mode=sapwood_mode,root_mode=root_mode,storage_mode=storage_mode,active=use)
    mass=jnp.where(use[:,None],target.mass,0.)
    cost=jnp.sum(mass,axis=-1)
    budget=recruitment_budget(seeds.germinated[0],cost,patch_area,use_pft=use)
    number=budget.number;active=budget.active
    proposed=seeds._replace(germinated=budget.remaining[None,:])
    leaf=jnp.zeros((n,leaf_age_capacity),dtype=mass.dtype).at[:,0].set(mass[:,0])
    pools=CohortCarbonPools(leaf,mass[:,1],mass[:,2],mass[:,4],mass[:,3],jnp.zeros(n,dtype=mass.dtype))
    pools=jax.tree.map(lambda x:jnp.where(active.reshape((n,)+(1,)*(x.ndim-1)),x,0.),pools)
    plants=CohortPlantState(jnp.where(active,diameter.value,0.),pools,phenology.state)
    residual=proposed.germinated[0]-seeds.germinated[0]+number/jnp.where(patch_area>0.,patch_area,1.)*carbon_total(pools)
    valid=(budget.valid&jnp.isfinite(patch_area)&(patch_area>0.)&jnp.all(jnp.where(use,
        phenology.valid&diameter.valid&target.valid&jnp.isfinite(ratio)&(ratio>0.)&(cost>0.),True))
        &jnp.all(jnp.isfinite(seeds.viable)&(seeds.viable>=0.))
        &jnp.all(jnp.isfinite(seeds.germinated)&(seeds.germinated>=0.))
        &jnp.all(jnp.isfinite(proposed.germinated)&(proposed.germinated>=0.))
        &jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<1e-10)))
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),proposed,seeds)
    return DefaultRecruitment(selected,plants,number,active,target,residual,valid)
