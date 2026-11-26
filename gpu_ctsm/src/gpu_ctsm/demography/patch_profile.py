"""Native structural-carbon profiles and patch-fusion difference predicate."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .canopy_transfer import _ordered_sum

PATCH_DBH_LOWER_EDGES=(0.,5.,20.,50.,100.,150.)


class PatchProfile(NamedTuple):
    value: object  # PFT,DBH bin; native uses structural kgC/patch m2 only
    unbinned_number: object
    valid: object


def patch_size_profile(diameter,number,structural_carbon,pft,patch_area,*,pft_capacity,
        active=True,lower_edges=PATCH_DBH_LOWER_EDGES):
    """Original patch_pft_size_profile shortest-first accumulation.

    Source label pft_agb_profile is misleading: use structural carbon only,
    without AGB fraction, leaves or sapwood. Lower edges are strict and upper
    edges inclusive; the last upper bound is the source literal 1e8 cm.
    Positive diameters above that bound remain unbinned, as in the source.
    """
    if jnp.ndim(patch_area)!=0:raise ValueError('pointwise patch area required')
    d=jnp.asarray(diameter);n=jnp.asarray(number);mass=jnp.asarray(structural_carbon);p=jnp.asarray(pft)
    if d.ndim!=1 or n.shape!=d.shape or mass.shape!=d.shape or p.shape!=d.shape:
        raise ValueError('matching one-dimensional source cohort arrays required')
    if not isinstance(pft_capacity,int) or pft_capacity<1:raise ValueError('positive static PFT capacity required')
    if not jnp.issubdtype(p.dtype,jnp.integer):raise ValueError('integer PFT indices required')
    m=jnp.broadcast_to(jnp.asarray(active,bool),d.shape)
    d=jnp.where(m,d,1.);n=jnp.where(m,n,0.);mass=jnp.where(m,mass,0.)
    lower=jnp.asarray(lower_edges,dtype=jnp.result_type(d,n,mass,1.))
    if lower.ndim!=1 or lower.size<1:raise ValueError('one-dimensional DBH lower edges required')
    upper=jnp.concatenate((lower[1:],jnp.array([1e8],dtype=lower.dtype)))
    valid=(jnp.isfinite(patch_area)&(patch_area>0.)&jnp.all(jnp.isfinite(lower)&(lower>=0.))
        &jnp.all(lower[1:]>lower[:-1])&(lower[-1]<1e8)
        &jnp.all(jnp.isfinite(d)&(d>0.)&jnp.isfinite(n)&(n>=0.)&jnp.isfinite(mass)&(mass>=0.))
        &jnp.all(jnp.where(m,(p>=0)&(p<pft_capacity),True)))
    def accumulate(carry,i):
        profile,unbinned=carry
        bins=m[i]&(d[i]>lower)&(d[i]<=upper)
        value=mass[i]*n[i]/jnp.where(patch_area>0.,patch_area,1.)
        profile=profile.at[jnp.clip(p[i],0,pft_capacity-1),:].add(jnp.where(bins,value,0.))
        return (profile,unbinned+jnp.where(m[i]&~jnp.any(bins),n[i],0.)),None
    (profile,unbinned),_=jax.lax.scan(accumulate,(jnp.zeros((pft_capacity,lower.size),lower.dtype),
        jnp.zeros((),lower.dtype)),jnp.arange(d.size-1,-1,-1))
    return PatchProfile(profile,unbinned,valid&jnp.all(jnp.isfinite(profile)))


class PatchFusionDecision(NamedTuple):
    fuse: object
    relative_difference: object
    forced_old: object
    forced_small: object
    valid: object


def patch_fusion_decision(profile1,age1,landuse1,nocomp1,profile2,age2,landuse2,nocomp2,
        profile_tolerance,*,nocomp=False,distinct=True):
    """Native age/minimum-biomass/profile test, before the loop's mutation.

    Same positive land-use labels and (when enabled) nocomp labels are required.
    Bareground label zero is outside native fuse_patches' landuse loop. Age
    forcing is strictly >200 years in BOTH patches; biomass forcing is <=.005
    kgC/m2 in both. Relative-difference equality to tolerance permits fusion.
    """
    if any(jnp.ndim(x)!=0 for x in (age1,age2,landuse1,landuse2,nocomp1,nocomp2,profile_tolerance,distinct)):
        raise ValueError('pointwise patch ages, labels and tolerance required')
    a=jnp.asarray(profile1);b=jnp.asarray(profile2)
    if a.shape!=b.shape or a.ndim!=2:raise ValueError('matching explicit PFT/DBH profiles required')
    for value in (landuse1,landuse2,nocomp1,nocomp2):
        if not jnp.issubdtype(jnp.asarray(value).dtype,jnp.integer):raise ValueError('integer patch class labels required')
    total=a+b
    difference=jnp.where(total>0.,jnp.abs(a-b)/jnp.where(total>0.,.5*total,1.),0.)
    old=(age1>200.)&(age2>200.)
    # Original SUM of a Fortran profile traverses its PFT dimension first.
    small=(_ordered_sum(jnp.ravel(a.T))<=.005)&(_ordered_sum(jnp.ravel(b.T))<=.005)
    allowed=old|small|~jnp.any(difference>profile_tolerance)
    classes=(landuse1==landuse2)&(jnp.asarray(landuse1)>0)
    if nocomp:classes=classes&(nocomp1==nocomp2)
    valid=(jnp.all(jnp.isfinite(a)&(a>=0.)&jnp.isfinite(b)&(b>=0.))
        &jnp.isfinite(age1)&(age1>=0.)&jnp.isfinite(age2)&(age2>=0.)
        &jnp.isfinite(profile_tolerance)&(profile_tolerance>=0.)
        &(jnp.asarray(landuse1)>=0)&(jnp.asarray(landuse2)>=0))
    if nocomp:valid=valid&(jnp.asarray(nocomp1)>=0)&(jnp.asarray(nocomp2)>=0)
    return PatchFusionDecision(valid&distinct&classes&allowed,difference,old,small,valid)
