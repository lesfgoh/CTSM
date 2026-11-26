"""Native treefall rate/count proposals and non-burning litter donation."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .canopy_transfer import _ordered_sum
from .patch_litter import patch_litter_valid


def _cohort_axes(shape,*values):
    for value in values:
        if jnp.shape(value) not in ((),shape):
            raise ValueError('cohort controls must be scalar or match the explicit cohort axis')


class DisturbanceRates(NamedTuple):
    rates: object
    landuse: object
    original_total: object
    valid: object


def cap_daily_disturbance(rates,landuse):
    """Original proportional 0.999 cap over ALL disturbance + LUH rates."""
    rates=jnp.asarray(rates);landuse=jnp.asarray(landuse)
    if rates.ndim!=1 or landuse.ndim!=1:raise ValueError('explicit disturbance and landuse axes required')
    total=_ordered_sum(rates)+_ordered_sum(landuse)
    cap=total>.999
    denominator=jnp.where(total>0.,total,1.)
    result=jnp.where(cap,.999*rates/denominator,rates)
    lu=jnp.where(cap,.999*landuse/denominator,landuse)
    valid=jnp.all(jnp.isfinite(rates)&(rates>=0.))&jnp.all(jnp.isfinite(landuse)&(landuse>=0.))
    return DisturbanceRates(result,lu,total,valid&jnp.isfinite(total))


def treefall_area_rate(crown_area,mortality_rate,canopy_layer,woody,patch_area,
        disturbance_fraction,years_per_day,*,active=True):
    """disturbance_rates treefall contribution, using PRE-integration area.

    Native caps annual mortality at one BEFORE multiplying frequency. This is
    not the same cap as daily deaths. Nonwoody upper canopies generate no area.
    Caller must apply the joint daily cap with other enabled disturbance modes.
    """
    crown_area=jnp.asarray(crown_area)
    if crown_area.ndim!=1:raise ValueError('explicit one-dimensional cohort area axis required')
    _cohort_axes(crown_area.shape,mortality_rate,canopy_layer,woody,active)
    if any(jnp.ndim(x)!=0 for x in (patch_area,disturbance_fraction,years_per_day)):
        raise ValueError('pointwise patch area, mortality fraction and frequency required')
    m=jnp.broadcast_to(jnp.asarray(active,bool),crown_area.shape)
    area=jnp.where(m,crown_area,0.);rate=jnp.where(m,mortality_rate,0.)
    eligible=m&(jnp.asarray(canopy_layer)==1)&jnp.asarray(woody,bool)
    values=jnp.where(eligible,disturbance_fraction*jnp.minimum(1.,rate)*years_per_day*area/jnp.where(patch_area>0.,patch_area,1.),0.)
    total=_ordered_sum(values[::-1])
    valid=(jnp.isfinite(patch_area)&(patch_area>0.)&jnp.isfinite(disturbance_fraction)
        &(disturbance_fraction>=0.)&(disturbance_fraction<=1.)&jnp.isfinite(years_per_day)&(years_per_day>0.)
        &jnp.all(jnp.where(m,jnp.isfinite(canopy_layer)&(jnp.asarray(canopy_layer)>=1)
            &(jnp.asarray(canopy_layer)==jnp.floor(jnp.asarray(canopy_layer))),True))
        &jnp.all(jnp.isfinite(area)&(area>=0.)&jnp.isfinite(rate)&(rate>=0.)))
    return total,valid&jnp.isfinite(total)


class TreefallCounts(NamedTuple):
    remaining: object
    copied: object  # native proposal; n<=0 copies are freed before insertion
    dead: object  # mortality_litter_fluxes, not reconstructed by subtraction
    impact_number: object  # understory woody impact deaths
    impact_rate: object  # native diagnostic individuals/year
    residual: object
    valid: object


def treefall_counts(number,mortality_rate,canopy_layer,woody,old_area,donated_area,
        disturbance_fraction,understory_death,years_per_day,*,active=True):
    """Literal treefall branches of spawn_patches and mortality_litter_fluxes.

    number is POST ordinary dndt integration/recruitment/fusion, with its actual
    carried mortality rate. Litter uses min(1,rate*freq*frac), while remaining
    canopy count uses frac*min(1,rate*freq). Both proposals are exposed exactly;
    a high-rate source cap mismatch fails the independent number journal.
    Upper-layer grasses follow the native canopy death branch even though
    they do not generate treefall area themselves. Understory grasses split
    without impact death. Copies enter layer one in the enclosing operation.
    """
    number=jnp.asarray(number)
    if number.ndim!=1:raise ValueError('explicit one-dimensional cohort count axis required')
    _cohort_axes(number.shape,mortality_rate,canopy_layer,woody,active)
    if any(jnp.ndim(x)!=0 for x in (old_area,donated_area,disturbance_fraction,understory_death,years_per_day)):
        raise ValueError('pointwise patch geometry and mortality controls required')
    m=jnp.broadcast_to(jnp.asarray(active,bool),number.shape)
    n=jnp.where(m,number,0.);r=jnp.where(m,mortality_rate,0.)
    top=jnp.asarray(canopy_layer)==1;w=jnp.asarray(woody,bool)
    fraction=donated_area/jnp.where(old_area>0.,old_area,1.)
    moved=n*donated_area/jnp.where(old_area>0.,old_area,1.)
    lower_copy=jnp.where(w,moved*(1.-understory_death),moved)
    copied=jnp.where(top,0.,lower_copy)
    remaining=jnp.where(top,n*(1.-disturbance_fraction*jnp.minimum(1.,r*years_per_day)),n*(1.-fraction))
    dead=jnp.where(top,n*jnp.minimum(1.,r*years_per_day*disturbance_fraction),
        jnp.where(w,understory_death*n*fraction,0.))
    impact=jnp.where(~top&w,moved*understory_death,0.)
    impact_rate=jnp.where(~top&w,moved*understory_death/jnp.where(years_per_day>0.,years_per_day,1.),0.)
    residual=remaining+copied+dead-n
    valid=(jnp.isfinite(old_area)&(old_area>0.)&jnp.isfinite(donated_area)&(donated_area>=0.)&(donated_area<=old_area)
        &jnp.isfinite(disturbance_fraction)&(disturbance_fraction>=0.)&(disturbance_fraction<=1.)
        &jnp.isfinite(understory_death)&(understory_death>=0.)&(understory_death<=1.)
        &jnp.isfinite(years_per_day)&(years_per_day>0.)
        &jnp.all(jnp.isfinite(n)&(n>=0.)&jnp.isfinite(r)&(r>=0.))
        &jnp.all(jnp.where(m,(jnp.asarray(canopy_layer)>=1)&(jnp.asarray(canopy_layer)==jnp.floor(jnp.asarray(canopy_layer))),True))
        &jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<=1e-12*jnp.maximum(n,1.))))
    return TreefallCounts(jnp.where(m,remaining,0.),jnp.where(m,copied,0.),jnp.where(m,dead,0.),
        jnp.where(m,impact,0.),jnp.where(m,impact_rate,0.),residual,valid)


class LitterDonation(NamedTuple):
    donor: object
    receiver: object
    stock_residual: object  # absolute kgC
    flux_residual: object  # max conserved fragmentation/seed-decay integral residual
    retain_weight: object  # kg absolute donor contribution -> kg/m2 remainder
    donate_weight: object  # kg absolute donor contribution -> kg/m2 new patch
    valid: object


def litter_donation_weights(old_area,donated_area,receiver_area,localization):
    """Source shared stock/death localization, including remainder <=1e-12."""
    if any(jnp.ndim(x)!=0 for x in (old_area,donated_area,receiver_area,localization)):
        raise ValueError('pointwise donation areas and localization required')
    remainder=old_area-donated_area
    retain=(1.-localization)*remainder/jnp.where(receiver_area+remainder>0.,receiver_area+remainder,1.)
    keep=jnp.where(remainder>1e-12,retain/jnp.where(remainder>0.,remainder,1.),0.)
    give=jnp.where(remainder>1e-12,(1.-retain)/jnp.where(receiver_area>0.,receiver_area,1.),
        1./jnp.where(receiver_area>0.,receiver_area,1.))
    valid=(jnp.isfinite(old_area)&(old_area>0.)&jnp.isfinite(donated_area)&(donated_area>=0.)&(donated_area<=old_area)
        &jnp.isfinite(receiver_area)&(receiver_area>0.)&(donated_area<=receiver_area)
        &jnp.isfinite(localization)&(localization>=0.)&(localization<=1.))
    return keep,give,valid


def donate_unburned_litter(donor,receiver,old_area,donated_area,receiver_area,*,localization=1.):
    """Complete non-burning TransLitterNewPatch fields, one donor at a time.

    Receiver already has the TOTAL grouped disturbed area. Stocks and seed
    banks move by localization. Only fragmentation and seed-decay receipts are
    copied by area: pre-disturbance input/germination diagnostics stay unchanged.
    Donor densities retain their old baseline and gain any retained donation;
    their future area shrinks outside this function. Multiple donors accumulate.
    """
    if jax.tree.structure(donor)!=jax.tree.structure(receiver):raise ValueError('matching complete litter structures required')
    for a,b in zip(jax.tree.leaves(donor),jax.tree.leaves(receiver)):
        if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError('matching litter trailing capacities and dtypes required')
    keep,give,good=litter_donation_weights(old_area,donated_area,receiver_area,localization)
    def stocks(a,b):
        absolute=jax.lax.optimization_barrier(a*donated_area)
        return a+absolute*keep,b+absolute*give
    donor_pools=jax.tree.map(lambda a,b:stocks(a,b)[0],donor.pools,receiver.pools)
    receiver_pools=jax.tree.map(lambda a,b:stocks(a,b)[1],donor.pools,receiver.pools)
    donor_seeds=jax.tree.map(lambda a,b:stocks(a,b)[0],donor.seeds,receiver.seeds)
    receiver_seeds=jax.tree.map(lambda a,b:stocks(a,b)[1],donor.seeds,receiver.seeds)
    flux=lambda a,b:b+a*donated_area/receiver_area
    receiver_frag=jax.tree.map(flux,donor.fragmented,receiver.fragmented)
    receiver_decay=jax.tree.map(flux,donor.seed_decay,receiver.seed_decay)
    d=donor._replace(pools=donor_pools,seeds=donor_seeds)
    new=receiver._replace(pools=receiver_pools,seeds=receiver_seeds,fragmented=receiver_frag,seed_decay=receiver_decay)
    from ..biogeochem.litter import litter_total
    carbon=lambda x:litter_total(x.pools)+jnp.sum(x.seeds.viable+x.seeds.germinated)
    remainder=old_area-donated_area
    residual=carbon(d)*remainder+carbon(new)*receiver_area-carbon(donor)*old_area-carbon(receiver)*receiver_area
    flux_error=jnp.array(0.,jnp.result_type(old_area,receiver_area,1.));flux_valid=jnp.array(True)
    for old,base,new_value in zip(jax.tree.leaves((donor.fragmented,donor.seed_decay)),
            jax.tree.leaves((receiver.fragmented,receiver.seed_decay)),jax.tree.leaves((receiver_frag,receiver_decay))):
        error=old*remainder+new_value*receiver_area-old*old_area-base*receiver_area
        flux_error=jnp.maximum(flux_error,jnp.max(jnp.abs(error)))
        scale=jnp.maximum(1.,jnp.abs(old*old_area)+jnp.abs(base*receiver_area))
        flux_valid=flux_valid&jnp.all(jnp.isfinite(error)&(jnp.abs(error)<=1e-12*scale))
    valid=(good&patch_litter_valid(donor)&patch_litter_valid(receiver)&patch_litter_valid(d)&patch_litter_valid(new)
        &flux_valid&jnp.isfinite(residual)&(jnp.abs(residual)<=1e-11*jnp.maximum(1.,jnp.abs(carbon(donor)*old_area)+jnp.abs(carbon(receiver)*receiver_area))))
    select=lambda a,b:jax.tree.map(lambda x,y:jnp.where(valid,x,y),a,b)
    return LitterDonation(select(d,donor),select(new,receiver),residual,flux_error,keep,give,valid)


class TreefallLitterDiagnostics(NamedTuple):
    above_wood: object  # absolute kgC, four fuel classes
    below_wood: object
    leaf: object  # absolute kgC by PFT
    root: object  # excludes storage released directly to viable seeds


class TreefallLitter(NamedTuple):
    donor: object
    receiver: object
    diagnostics: TreefallLitterDiagnostics
    dead_carbon: object  # absolute kgC removed from plants
    carbon_residual: object
    valid: object


def treefall_mortality_litter(donor,receiver,pools,dead_number,diameter,pft,
        root_fraction,tissue_parameters,storage_to_seed,old_area,donated_area,
        receiver_area,*,active=True):
    """Native mortality_litter_fluxes, C12 without plant hydraulics.

    dead_number is the literal POST-integration death proposal from
    treefall_counts. The enclosing operation must also require its valid flag.
    Cohorts are tallest-first; native additions traverse shortest-first. Stocks
    change immediately, bypassing incoming/fragmentation/rain diagnostics.
    Storage-to-seed carbon enters viable seeds, not the seed-rain receipt.
    Diagnostic outputs are increments to the enclosing site's absolute ledger.
    """
    from ..biogeochem.turnover import active_pools,carbon_total
    from ..biogeochem.litter import adjust_fuel_partition,litter_total
    n=jnp.asarray(dead_number)
    if n.ndim!=1:raise ValueError('explicit one-dimensional cohort death axis required')
    capacity=n.shape[0];_cohort_axes(n.shape,diameter,pft,storage_to_seed,active)
    if pools.storage.shape!=n.shape or pools.leaf.shape[:-1]!=n.shape:
        raise ValueError('matching per-cohort carbon pools required')
    if root_fraction.ndim!=2 or root_fraction.shape!=(capacity,donor.pools.root.shape[-1]):
        raise ValueError('explicit cohort by soil-layer root fractions required')
    if jax.tree.structure(donor)!=jax.tree.structure(receiver):raise ValueError('matching complete litter structures required')
    for a,b in zip(jax.tree.leaves(donor),jax.tree.leaves(receiver)):
        if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError('matching litter trailing capacities and dtypes required')
    q=tissue_parameters
    for value in (q.woody,q.aboveground_fraction):_cohort_axes(n.shape,value)
    for value,size in ((q.leaf_chemistry,3),(q.root_chemistry,3),(q.fuel_fraction,4)):
        if jnp.shape(value) not in ((size,),(capacity,size)):raise ValueError('matching cohort chemical/fuel axes required')
    m=jnp.broadcast_to(jnp.asarray(active,bool),n.shape);p=active_pools(pools,m)
    n=jnp.where(m,n,0.);d=jnp.where(m,diameter,10.)
    pft=jnp.broadcast_to(jnp.asarray(pft),n.shape);seed_fraction=jnp.where(m,storage_to_seed,0.)
    root=jnp.where(m[:,None],root_fraction,0.)
    woody=jnp.broadcast_to(jnp.asarray(q.woody,bool),n.shape)
    agb=jnp.where(m,q.aboveground_fraction,1.)
    leafchem=jnp.where(m[:,None],q.leaf_chemistry,jnp.array([1.,0.,0.]))
    rootchem=jnp.where(m[:,None],q.root_chemistry,jnp.array([1.,0.,0.]))
    fuel=jnp.where(m[:,None],q.fuel_fraction,jnp.array([1.,0.,0.,0.]))
    partition=adjust_fuel_partition(d,fuel)
    keep,give,geometry=litter_donation_weights(old_area,donated_area,receiver_area,0.)
    pft_capacity=donor.seeds.viable.shape[0]
    zero=lambda shape:jnp.zeros(shape,dtype=n.dtype)
    diag=TreefallLitterDiagnostics(zero((4,)),zero((4,)),zero((pft_capacity,)),zero((pft_capacity,)))
    def step(index,state):
        donor,receiver,diag=state;i=capacity-1-index
        stem=p.structural[i]+p.sapwood[i]
        leaf=jnp.sum(p.leaf[i])+jnp.where(woody[i],0.,stem)
        ag=n[i]*jnp.where(woody[i],stem,0.)*agb[i]
        bg=n[i]*jnp.where(woody[i],stem,0.)*(1.-agb[i])
        root_mass=p.fine_root[i]+p.storage[i]*(1.-seed_fraction[i])
        seed=n[i]*p.storage[i]*seed_fraction[i]
        slot=jnp.clip(pft[i],0,pft_capacity-1).astype(jnp.int32)
        def add(target,weight):
            old=target.pools
            # Keep the original multiplication order before each stock addition.
            added=old._replace(
                above_wood=old.above_wood+ag*partition.fractions[i]*weight,
                below_wood=old.below_wood+bg*root[i][None,:]*partition.fractions[i][:,None]*weight,
                leaf=old.leaf+n[i]*(leaf+p.reproduction[i])*weight*leafchem[i],
                root=old.root+n[i]*root[i][None,:]*root_mass*weight*rootchem[i][:,None])
            seeds=target.seeds._replace(viable=target.seeds.viable.at[slot].add(seed*weight))
            return target._replace(pools=added,seeds=seeds)
        diag=TreefallLitterDiagnostics(diag.above_wood+partition.fractions[i]*ag,
            diag.below_wood+partition.fractions[i]*bg,
            diag.leaf.at[slot].add(n[i]*(leaf+p.reproduction[i])),
            diag.root.at[slot].add(n[i]*root_mass))
        return add(donor,keep),add(receiver,give),diag
    proposed_donor,proposed_receiver,diag=jax.lax.fori_loop(0,capacity,step,(donor,receiver,diag))
    carbon=lambda x:litter_total(x.pools)+jnp.sum(x.seeds.viable+x.seeds.germinated)
    dead_carbon=_ordered_sum((carbon_total(p)*n)[::-1])
    # Baseline donor area has already lost AD; existing-litter donation is a
    # separate earlier operation. This journal accounts only for new deaths.
    residual=((carbon(proposed_donor)-carbon(donor))*(old_area-donated_area)
        +(carbon(proposed_receiver)-carbon(receiver))*receiver_area-dead_carbon)
    valid=(geometry&patch_litter_valid(donor)&patch_litter_valid(receiver)
        &patch_litter_valid(proposed_donor)&patch_litter_valid(proposed_receiver)
        &jnp.all(jnp.isfinite(n)&(n>=0.))&jnp.all(partition.valid)
        &jnp.all(jnp.isfinite(agb)&(agb>=0.)&(agb<=1.))
        &jnp.all(jnp.isfinite(seed_fraction)&(seed_fraction>=0.)&(seed_fraction<=1.))
        &jnp.all(jnp.where(m,(pft>=0)&(pft<pft_capacity)&(pft==jnp.floor(pft)),True))
        &jnp.all(jnp.isfinite(root)&(root>=0.))
        &jnp.all(jnp.where(m,jnp.abs(jnp.sum(root,axis=-1)-1.)<1e-10,True))
        &jnp.isfinite(residual)&(jnp.abs(residual)<=1e-10*jnp.maximum(1.,jnp.abs(dead_carbon))))
    for value in p:valid=valid&jnp.all(jnp.isfinite(value))
    for chemistry in (leafchem,rootchem):
        valid=valid&jnp.all(jnp.isfinite(chemistry)&(chemistry>=0.))&jnp.all(jnp.abs(jnp.sum(chemistry,axis=-1)-1.)<1e-10)
    for value in diag:valid=valid&jnp.all(jnp.isfinite(value))
    select=lambda a,b:jax.tree.map(lambda x,y:jnp.where(valid,x,y),a,b)
    return TreefallLitter(select(proposed_donor,donor),select(proposed_receiver,receiver),
        jax.tree.map(lambda x:jnp.where(valid,x,0.),diag),dead_carbon,residual,valid)


class TreefallImpact(NamedTuple):
    rate: object  # per-cohort absolute individuals/year, aggregate by size/PFT
    carbon_flux: object  # source legacy unit conversion, aggregate by PFT
    aboveground_flux: object  # source storage included with woody agb fraction
    valid: object


def treefall_impact_diagnostics(counts,pools,aboveground_fraction,*,active=True):
    """Literal spawn_patches understory impact diagnostic increments.

    Source total_c excludes reproduction. Preserve its legacy g_per_kg *
    days_per_sec * years_per_day * ha_per_m2 conversion instead of inferring
    another normalization. No per-area division occurs at this boundary.
    Outputs retain cohort ancestry for the host's source size/PFT bins.
    """
    from ..biogeochem.turnover import active_pools
    rate=jnp.asarray(counts.impact_rate)
    if rate.ndim!=1:raise ValueError('explicit one-dimensional cohort impact axis required')
    _cohort_axes(rate.shape,aboveground_fraction,active)
    if pools.storage.shape!=rate.shape or pools.leaf.shape[:-1]!=rate.shape:
        raise ValueError('matching per-cohort carbon pools required')
    m=jnp.broadcast_to(jnp.asarray(active,bool),rate.shape);p=active_pools(pools,m)
    rate=jnp.where(m,rate,0.);agb=jnp.where(m,aboveground_fraction,1.)
    leaf=jnp.sum(p.leaf,axis=-1)
    total=p.sapwood+p.structural+leaf+p.fine_root+p.storage
    above=(p.sapwood+p.structural+p.storage)*agb+leaf
    convert=lambda mass:rate*mass*1000.*(1./86400.)*(1./365.)*1.e-4
    carbon=convert(total);above=convert(above)
    valid=(counts.valid&jnp.all(jnp.isfinite(rate)&(rate>=0.))
        &jnp.all(jnp.isfinite(agb)&(agb>=0.)&(agb<=1.))
        &jnp.all(jnp.isfinite(carbon)&jnp.isfinite(above)))
    for value in p:valid=valid&jnp.all(jnp.isfinite(value))
    return TreefallImpact(rate,carbon,above,valid)
