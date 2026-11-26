"""FATES fragmenting litter -> HLM carbon boundary, no decomposition advance."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.litter import litter_total,litter_valid


class SoilLitterBoundary(NamedTuple):
    daily_mass: jax.Array  # (..., chemical class, decomposition layer), kgC/site m2/day
    flux: jax.Array  # same axes, gC/soil m3/s; hold for the following host day
    surface_profile: jax.Array  # (..., decomposition layer), normalized mass fractions
    residual: jax.Array
    valid: jax.Array


def soil_litter_boundary(fragmented,patch_fraction,decomp_thickness,decomp_id,max_rooting_index,
        wood_cellulose,wood_lignin,*,daily_import=None,seed_decay=None,seed_leaf_chemistry=None):
    """Selected carbon FluxIntoLitterPools branch; source patch/soil/decomp axes.

    fragmented must have an explicit patch axis, including for one patch.
    decomp_id is the ZERO-BASED soil -> decomposition-layer map. Inputs are
    daily fragmenting-pool exports, not same-day fresh tissue losses. Optional
    daily_import is a site-area chemical/decomp mass receipt (e.g. root efflux)
    already in kgC/m2/day. Optional seed_decay contains viable and germinated
    decay receipts. MIMICS quality diagnostics are outside this interface.
    """
    if fragmented.above_wood.ndim<2:raise ValueError('explicit patch axis required')
    dz=jnp.asarray(decomp_thickness);ids=jnp.asarray(decomp_id);root=jnp.asarray(max_rooting_index)
    if not jnp.issubdtype(ids.dtype,jnp.integer) or not jnp.issubdtype(root.dtype,jnp.integer):
        raise ValueError('integer decomposition map and rooting index required')
    n=fragmented.root.shape[-1];nd=dz.shape[-1]
    if nd<1 or ids.shape[-1:]!=(n,):raise ValueError('matching soil/decomposition axes required')
    fraction=jnp.asarray(patch_fraction)
    if fraction.shape[-1:]!=fragmented.above_wood.shape[-2:-1]:raise ValueError('patch fractions must match litter patch axis')
    effective=jnp.maximum(root,1);neff=jnp.minimum(nd,effective)
    # Match the source midpoint-based exp(-10*z)*dz profile, not a pointwise
    # concentration profile; division by thickness happens only at the boundary.
    midpoint=jnp.cumsum(dz,axis=-1)-.5*dz
    profile=jnp.where(jnp.arange(nd)<neff[...,None],jnp.exp(-10.*midpoint)*dz,0.)
    norm=jnp.sum(profile,axis=-1)
    profile=profile/jnp.where(norm>0.,norm,1.)[...,None]
    chemistry=jnp.stack(jnp.broadcast_arrays(jnp.zeros_like(jnp.asarray(wood_cellulose)),
        jnp.asarray(wood_cellulose),jnp.asarray(wood_lignin)),axis=-1)
    surface=fragmented.leaf+jnp.sum(fragmented.above_wood,axis=-1)[...,None]*chemistry[...,None,:]
    below=fragmented.root+jnp.sum(fragmented.below_wood,axis=-2)[...,None,:]*chemistry[...,None,:,None]
    surface=jnp.sum(surface*fraction[...,None],axis=-2)
    below=jnp.sum(below*fraction[...,None,None],axis=-3)
    active=jnp.arange(n)<effective[...,None]
    mapping=jax.nn.one_hot(ids,nd)*active[...,None]
    mass=surface[..., :,None]*profile[...,None,:]+jnp.einsum('...cj,...jd->...cd',below,mapping)
    imported=jnp.zeros_like(mass) if daily_import is None else jnp.broadcast_to(daily_import,mass.shape)
    seed_valid = jnp.array(True)
    if seed_decay is not None:
        from ..demography.seeds import seed_litter_boundary
        from types import SimpleNamespace

        seed = seed_litter_boundary(SimpleNamespace(viable_decay=seed_decay.viable,
            germinated_decay=seed_decay.germinated, valid=jnp.array(True)),
            fraction, seed_leaf_chemistry, profile)
        imported = imported + seed.daily_mass
        seed_valid = seed.valid
    mass=mass+imported
    flux=(1./86400.)*1000.*mass/dz[...,None,:]
    source=jnp.sum(litter_total(fragmented)*fraction,axis=-1)+jnp.sum(imported,axis=(-2,-1))
    residual=jnp.sum(flux*dz[...,None,:],axis=(-2,-1))*86400./1000.-source
    inactive_mass=jnp.sum(jnp.where(active[...,None,:],0.,below),axis=(-2,-1))
    valid=(seed_valid&jnp.all(litter_valid(fragmented),axis=-1)&jnp.all(jnp.isfinite(fraction)&(fraction>=0.),axis=-1)
        &(jnp.abs(jnp.sum(fraction,axis=-1)-1.)<1e-10)&(effective<=n)
        &jnp.all(jnp.where(active,(ids>=0)&(ids<neff[...,None]),True),axis=-1)
        &jnp.all(jnp.isfinite(dz)&(dz>0.),axis=-1)&jnp.isfinite(norm)&(norm>0.)
        &jnp.all(jnp.isfinite(chemistry)&(chemistry>=0.),axis=-1)
        &(jnp.abs(jnp.sum(chemistry,axis=-1)-1.)<1e-10)&(inactive_mass==0.)
        &jnp.all(jnp.isfinite(imported)&(imported>=0.),axis=(-2,-1))
        &jnp.all(jnp.where((jnp.arange(nd)<neff[...,None])[...,None,:],True,mass==0.),axis=(-2,-1))
        &jnp.all(jnp.isfinite(flux)&(flux>=0.),axis=(-2,-1))
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return SoilLitterBoundary(mass,flux,profile,residual,valid)


def demographic_soil_litter_boundary(patches, site_area, decomp_thickness, decomp_id,
        max_rooting_index, wood_cellulose, wood_lignin, seed_leaf_chemistry):
    """Export daily litter receipts after spawning, fusion and termination."""
    active = patches.active
    safe_area = jnp.where(site_area > 0., site_area, 1.)
    fraction = jnp.where(active, patches.area, 0.) / safe_area

    def mask(x):
        shape = (active.size,) + (1,) * (x.ndim - 1)
        return jnp.where(active.reshape(shape), x, 0.)

    result = soil_litter_boundary(
        jax.tree.map(mask, patches.litter.fragmented), fraction,
        decomp_thickness, decomp_id, max_rooting_index, wood_cellulose, wood_lignin,
        seed_decay=jax.tree.map(mask, patches.litter.seed_decay),
        seed_leaf_chemistry=seed_leaf_chemistry)
    return result._replace(valid=result.valid & jnp.isfinite(site_area) & (site_area > 0.))
