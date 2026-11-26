"""FatesSoilBGCFluxMod patch root/woody exports for methane exchange."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class FatesPatchRoots(NamedTuple):
    root_fraction: jax.Array  # patch,physical layer; source unweighted cohort sum, normalized
    fine_root_carbon: jax.Array  # gC/m2 patch
    woody_fraction: jax.Array  # woody cohort crown area / total cohort crown area
    valid: jax.Array


def cold_patch_roots(patch_capacity,physical_layers):
    return FatesPatchRoots(jnp.zeros((patch_capacity,physical_layers)),
        jnp.zeros(patch_capacity),jnp.zeros(patch_capacity),jnp.asarray(True))


def patch_roots_valid(boundary):
    roots=boundary.root_fraction;carbon=boundary.fine_root_carbon;wood=boundary.woody_fraction
    if roots.ndim!=2 or carbon.shape!=roots.shape[:1] or wood.shape!=carbon.shape:
        raise ValueError('matching complete patch/root capacities required')
    total=jnp.sum(roots,axis=-1)
    return (boundary.valid&jnp.all(jnp.isfinite(roots)&(roots>=0.))
        &jnp.all((total==0.)|(jnp.abs(total-1.)<1e-10))
        &jnp.all(jnp.isfinite(carbon)&(carbon>=0.))&jnp.all(jnp.isfinite(wood)&(wood>=0.)&(wood<=1.)))


def fates_patch_roots(root_fraction,fine_root_carbon,cohort_number,cohort_crown_area,
        woody,patch_id,patch_area,isnew,*,bare=False,active=True):
    """Selected native daily HLM root/aerenchyma publication, before holding.

    root_fraction is per cohort; crown area is TOTAL cohort crown area, m2.
    Source rootfr_pa sums each established cohort profile WITHOUT weighting
    by population, fine-root carbon or crown area, then normalizes by depth.
    Fine-root carbon instead uses population/patch area, and woody fraction
    uses crown area. New/inactive cohorts and bare patches contribute nothing.
    The host must publish/hold these fields in its atomic daily checkpoint.
    """
    roots=jnp.asarray(root_fraction);area=jnp.asarray(patch_area);ids=jnp.asarray(patch_id)
    if roots.ndim!=2 or area.ndim!=1 or ids.shape!=(roots.shape[0],):
        raise ValueError('explicit cohort/layer and complete patch mapping required')
    n,nlev=roots.shape;np=area.size
    if np<1 or nlev<1 or not jnp.issubdtype(ids.dtype,jnp.integer):
        raise ValueError('positive capacities and integer patch indices required')
    if any(jnp.shape(x)!=(n,) for x in (fine_root_carbon,cohort_number,cohort_crown_area,woody,isnew)):
        raise ValueError('explicit per-cohort root export fields required')
    bare=jnp.broadcast_to(jnp.asarray(bare,bool),area.shape)
    active=jnp.broadcast_to(jnp.asarray(active,bool),(n,))&~jnp.asarray(isnew,bool)
    index=jnp.clip(ids,0,np-1)
    mask=active&~bare[index]
    profile=jnp.where(mask[:,None],roots,0.)
    number=jnp.where(mask,cohort_number,0.)
    carbon=jnp.where(mask,fine_root_carbon,0.)
    crown=jnp.where(mask,cohort_crown_area,0.)
    safe_area=jnp.where((area>0.)&jnp.isfinite(area),area,1.)
    def add(carry,row):
        root,total_carbon,wood,total_area=carry
        i,p=row
        return (root.at[p].add(profile[i]),
            total_carbon.at[p].add(carbon[i]*number[i]/safe_area[p]*1000.),
            wood.at[p].add(jnp.where(woody[i],crown[i],0.)),total_area.at[p].add(crown[i])),None
    (profile,carbon,wood,crown),_=jax.lax.scan(add,
        (jnp.zeros((np,nlev)),jnp.zeros(np),jnp.zeros(np),jnp.zeros(np)),(jnp.arange(n),index))
    total=jnp.sum(profile,axis=-1)
    profile=profile/jnp.where(total>1e-30,total,1.)[:,None]
    fraction=jnp.where(crown>1e-30,wood/jnp.where(crown>1e-30,crown,1.),0.)
    valid=(jnp.all(jnp.where(active,(ids>=0)&(ids<np),True))
        &jnp.all(jnp.where(~bare,jnp.isfinite(area)&(area>0.),True))
        &jnp.all(jnp.where(mask[:,None],jnp.isfinite(roots)&(roots>=0.),True))
        &jnp.all(jnp.where(mask,jnp.abs(jnp.sum(roots,axis=-1)-1.)<1e-10,True)))
    for value in (fine_root_carbon,cohort_number,cohort_crown_area):
        valid=valid&jnp.all(jnp.where(mask,jnp.isfinite(value)&(jnp.asarray(value)>=0.),True))
    valid=valid&jnp.all(jnp.isfinite(profile))&jnp.all(jnp.isfinite(carbon))&jnp.all(jnp.isfinite(fraction))
    return FatesPatchRoots(profile,carbon,fraction,valid)


def demographic_patch_roots(patches, pft_root_fraction, pft_woody):
    """Build the native methane root export from the current patch inventory."""
    from ..biogeophys.root_profiles import map_pft

    cohorts = patches.cohorts
    bare = ~patches.active | (patches.nocomp_label == 0)
    active = ~bare[:, None] & cohorts.active & ~cohorts.isnew
    roots = map_pft(pft_root_fraction, cohorts.pft, trailing_axes=1, active=active)
    woody = map_pft(pft_woody, cohorts.pft, active=active)
    count = cohorts.number.size
    patch_slot = jnp.broadcast_to(jnp.arange(patches.active.size)[:, None],
                                  cohorts.number.shape)
    # Reverse patch order only. Cohorts are already tallest first.
    def ordered(x):
        return x[::-1].reshape((count,) + x.shape[2:])

    export = fates_patch_roots(
        ordered(roots.values), ordered(cohorts.plants.carbon.fine_root),
        ordered(cohorts.number), ordered(patches.canopy.crown_area),
        ordered(woody.values), ordered(patch_slot), patches.area,
        ordered(cohorts.isnew), bare=bare, active=ordered(active))
    return export._replace(valid=export.valid & jnp.all(roots.valid & woody.valid))
