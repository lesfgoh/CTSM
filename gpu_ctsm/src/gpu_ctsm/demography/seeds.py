"""Selected C12 reproduction release and native cross-patch seed rain."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class ReproductionRelease(NamedTuple):
    pools: object
    released: jax.Array  # kgC/individual
    reference: jax.Array  # source reproductive val0 = remaining - net_alloc
    valid: jax.Array


def release_reproduction(pools,net_allocation,*,mass_fraction=1.,active=True):
    """PRTReproRelease preserves the allocation receipt, not a turnover flux."""
    if jnp.shape(net_allocation)!=pools.reproduction.shape:
        raise ValueError('explicit matching reproductive allocation receipt required')
    m=jnp.asarray(active,bool)
    old=jnp.where(m,pools.reproduction,0.)
    fraction=jnp.where(m,mass_fraction,0.)
    released=fraction*old
    remaining=old-released
    valid=jnp.all(jnp.where(m,jnp.isfinite(old)&(old>=0.)&jnp.isfinite(fraction)
        &(fraction>=0.)&(fraction<=1.)&jnp.isfinite(net_allocation),True))
    candidate=pools._replace(reproduction=jnp.where(m,remaining,pools.reproduction))
    selected=jax.tree.map(lambda new,prior:jnp.where(valid,new,prior),candidate,pools)
    reference=jnp.where(m,remaining-net_allocation,pools.reproduction)
    return ReproductionRelease(selected,released,reference,valid)


class SiteSeedRain(NamedTuple):
    total: jax.Array  # PFT kgC/site/day
    dying_storage: jax.Array  # cohort kgC/site/day; not removed from survivors
    valid: jax.Array


def site_seed_rain(released,storage,number,number_derivative,storage_reproduction_fraction,
        cohort_pft,pft_capacity,*,years_per_day=1./365.,active=True):
    """SeedUpdate uses pre-mortality counts and the non-disturbance dndt."""
    ids=jnp.asarray(cohort_pft);count=jnp.asarray(number)
    if count.ndim!=1 or ids.shape!=count.shape or not jnp.issubdtype(ids.dtype,jnp.integer):
        raise ValueError('explicit cohort count and integer PFT mapping required')
    if pft_capacity<1:raise ValueError('positive fixed PFT capacity required')
    m=jnp.broadcast_to(jnp.asarray(active,bool),count.shape)
    for value in (released,storage,number_derivative,storage_reproduction_fraction):
        if jnp.shape(value)!=count.shape:raise ValueError('matching per-cohort seed inputs required')
    release=jnp.where(m,released,0.);store=jnp.where(m,storage,0.)
    derivative=jnp.where(m,number_derivative,0.);fraction=jnp.where(m,storage_reproduction_fraction,0.)
    dying=-store*fraction*derivative*years_per_day
    inputs=release*jnp.where(m,count,0.)+dying
    def add(total,row):
        index,value=row
        return total.at[index].add(value),None
    rain,_=jax.lax.scan(add,jnp.zeros(pft_capacity,dtype=inputs.dtype),
        (jnp.clip(ids,0,pft_capacity-1),inputs))
    valid=(jnp.isfinite(years_per_day)&(years_per_day>0.)
        &jnp.all(jnp.where(m,(ids>=0)&(ids<pft_capacity)&jnp.isfinite(count)&(count>=0.)
            &jnp.isfinite(release)&(release>=0.)&jnp.isfinite(store)&(store>=0.)
            &jnp.isfinite(derivative)&(derivative<=0.)&jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.),True))
        &jnp.all(jnp.isfinite(rain)&(rain>=0.)))
    return SiteSeedRain(rain,dying,valid)


class SeedDistribution(NamedTuple):
    local: jax.Array  # patch,PFT kgC/patch m2/day
    external: jax.Array
    exported: jax.Array  # PFT kgC/site/day
    external_total: jax.Array  # kgC/site/day, actual patch-weighted import
    residual: jax.Array  # site kgC/day
    valid: jax.Array


def distribute_seed_rain(rain,site_area,patch_area,use_pft,supplement,external_import,
        dispersal_fraction,*,dispersal=False,nocomp_labels=None,years_per_day=1./365.):
    """Native C12 default regeneration, including nocomp seed localization.

    supplement is kgC/m2/year; external_import is kgC/site/day from neighbors.
    Zero-based nocomp labels use -1 for the source's bare-PFT label zero.
    Native localization restricts local rain and prescribed supplementation;
    imported neighboring seeds still enter all enabled PFTs on every patch.
    No TRS non-seed reproductive decay or seedling dynamics is inferred here.
    """
    total=jnp.asarray(rain.total);area=jnp.asarray(patch_area);use=jnp.asarray(use_pft,bool)
    if total.ndim!=1 or area.ndim!=1 or use.shape!=total.shape:raise ValueError('complete patch and PFT axes required')
    for value in (supplement,external_import,dispersal_fraction):
        if jnp.shape(value)!=total.shape:raise ValueError('explicit per-PFT seed parameters required')
    safe_site=jnp.where(jnp.asarray(site_area)>0.,site_area,1.)
    fraction=jnp.asarray(dispersal_fraction) if dispersal else jnp.zeros_like(total)
    scale=jnp.ones((area.size,total.size));supply=jnp.broadcast_to(supplement,scale.shape)
    labels_valid=True
    if nocomp_labels is not None:
        labels=jnp.asarray(nocomp_labels)
        if labels.shape!=area.shape or not jnp.issubdtype(labels.dtype,jnp.integer):
            raise ValueError('integer nocomp label for every patch required')
        allowed=labels[:,None]==jnp.arange(total.size)
        matching_area=jnp.sum(jnp.where(allowed,area[:,None],0.),axis=0)
        scale=jnp.where(allowed,safe_site/jnp.where(matching_area>0.,matching_area,1.)[None,:],0.)
        supply=jnp.where(allowed,supply,0.)
        labels_valid=jnp.all((labels>=-1)&(labels<total.size))
    local=jnp.where(use[None,:],scale*(1.-fraction)[None,:]*total[None,:]/safe_site,0.)
    external=jnp.where(use[None,:],supply*years_per_day+jnp.asarray(external_import)[None,:]/safe_site,0.)
    exported=total*fraction
    imported=jnp.sum(external*area[:,None])
    residual=jnp.sum(total)+imported-jnp.sum((local+external)*area[:,None])-jnp.sum(exported)
    valid=(rain.valid&labels_valid&jnp.isfinite(site_area)&(site_area>0.)
        &jnp.all(jnp.isfinite(area)&(area>0.))&(jnp.abs(jnp.sum(area)-site_area)<1e-10*safe_site)
        &jnp.isfinite(years_per_day)&(years_per_day>0.)
        &jnp.all(jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.))
        &jnp.all(jnp.isfinite(supplement)&(jnp.asarray(supplement)>=0.))
        &jnp.all(jnp.isfinite(external_import)&(jnp.asarray(external_import)>=0.))
        &jnp.all(jnp.isfinite(local)&(local>=0.))&jnp.all(jnp.isfinite(external)&(external>=0.))
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return SeedDistribution(local,external,exported,imported,residual,valid)


class DefaultSeedBank(NamedTuple):
    viable: jax.Array  # patch,PFT kgC/m2
    germinated: jax.Array  # recruitment construction stock, not cohort count


class SeedBankStep(NamedTuple):
    state: DefaultSeedBank
    viable_decay: jax.Array  # direct soil-litter export, kgC/m2/day
    germinated_decay: jax.Array
    germination: jax.Array  # actual source-capped transfer
    residual: jax.Array  # per patch/PFT kgC/m2
    valid: jax.Array


def default_seed_bank_step(initial,local,external,decay_rate,germination_rate,leaf_habit,
        cold_status,drought_status,*,years_per_day=1./365.):
    """Default SeedDecay/SeedGermination/PreDisturbanceIntegrateLitter.

    Decay and potential germination use OLD stocks. Germination has the native
    1 kgC/m2/year cap and cold/drought phenology gates, then is limited by net
    available viable seed including current rain. Decayed seeds go directly
    to the host soil boundary, not through fragmenting leaf-litter stores.
    Recruitment must separately consume germinated stock; TRS is not selected.
    """
    seed=initial.viable;germ=initial.germinated
    if seed.shape!=germ.shape or jnp.shape(local)!=seed.shape or jnp.shape(external)!=seed.shape:
        raise ValueError('matching complete patch/PFT seed banks and rain required')
    decay=seed*jnp.asarray(decay_rate)*years_per_day
    germ_decay=germ*jnp.asarray(decay_rate)*years_per_day
    potential=jnp.minimum(seed*jnp.asarray(germination_rate),1.)*years_per_day
    habit=jnp.asarray(leaf_habit);cold=jnp.asarray(cold_status);drought=jnp.asarray(drought_status)
    halted=((habit==2)&((cold==0)|(cold==1)))|(((habit==3)|(habit==4))&((drought==0)|(drought==1)|(drought==4)))
    potential=jnp.where(halted,0.,potential)
    available=seed+local+external-decay
    actual=jnp.minimum(potential,available)
    proposed=DefaultSeedBank(available-actual,germ+actual-germ_decay)
    residual=proposed.viable+proposed.germinated-seed-germ-local-external+decay+germ_decay
    valid=jnp.isfinite(years_per_day)&(years_per_day>0.)
    for value in (seed,germ,local,external,decay_rate,germination_rate,proposed.viable,proposed.germinated,actual):
        valid=valid&jnp.all(jnp.isfinite(value)&(jnp.asarray(value)>=0.))
    valid=valid&jnp.all(jnp.isin(habit,jnp.array([1,2,3,4])))
    valid=valid&jnp.all(jnp.isin(cold,jnp.array([0,1,2])))&jnp.all(jnp.isin(drought,jnp.array([0,1,2,3,4])))
    valid=valid&jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),proposed,initial)
    return SeedBankStep(selected,decay,germ_decay,actual,residual,valid)


class SeedLitterBoundary(NamedTuple):
    daily_mass: jax.Array  # chemical class,decomposition layer kgC/site m2/day
    residual: jax.Array
    valid: jax.Array


def seed_litter_boundary(step,patch_fraction,leaf_chemistry,surface_profile):
    """Native seed decay -> HLM surface profile, bypassing fragmentation.

    surface_profile is the authoritative normalized profile from the regular
    soil_litter_boundary. Supply this daily_mass as its daily_import once;
    adding it to fragmenting leaf pools would create a non-source delay.
    """
    decay=step.viable_decay+step.germinated_decay
    weights=jnp.asarray(patch_fraction);chem=jnp.asarray(leaf_chemistry);profile=jnp.asarray(surface_profile)
    if decay.ndim!=2 or weights.shape!=decay.shape[:1] or chem.shape!=(decay.shape[1],3) or profile.ndim!=1:
        raise ValueError('explicit patch/PFT, chemistry and decomposition profile required')
    chemical=jnp.einsum('pf,p,fc->c',decay,weights,chem)
    mass=chemical[:,None]*profile[None,:]
    residual=jnp.sum(mass)-jnp.sum(decay*weights[:,None])
    valid=(step.valid&jnp.all(jnp.isfinite(weights)&(weights>=0.))&(jnp.abs(jnp.sum(weights)-1.)<1e-10)
        &jnp.all(jnp.isfinite(chem)&(chem>=0.))&jnp.all(jnp.abs(jnp.sum(chem,axis=-1)-1.)<1e-10)
        &jnp.all(jnp.isfinite(profile)&(profile>=0.))&(jnp.abs(jnp.sum(profile)-1.)<1e-10)
        &jnp.all(jnp.isfinite(mass)&(mass>=0.))&jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return SeedLitterBoundary(mass,residual,valid)
