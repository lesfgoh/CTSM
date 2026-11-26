"""Apply explicit direct/diffuse VIS/NIR forcing to normalized Norman outputs."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..biogeophys.canopy_profiles import absorbed_par_to_leaf
from .norman import NormanInputs, NormanOutput


class ShortwaveFluxes(NamedTuple):
    reflected: jax.Array  # (..., band), W/m2 vegetated ground
    canopy_absorbed: jax.Array  # includes leaf/stem/snow absorption
    ground_absorbed: jax.Array
    budget_error: jax.Array  # after FATES' albedo correction
    raw_budget_error: jax.Array  # before correction
    leaf_area: jax.Array  # (..., canopy, PFT, leaf, sunshade), m2 leaf/m2 ground
    absorbed_par: jax.Array  # same shape, W/m2 ground
    leaf_par: jax.Array  # same shape, umol photons/m2 leaf/s
    valid: jax.Array


def apply_shortwave(inputs: NormanInputs, radiation: NormanOutput,
                    direct_shortwave, diffuse_shortwave, *, initial_defaults=False) -> ShortwaveFluxes:
    """Apply W/m2 inputs with explicit (..., band=VIS,NIR) axes.

    These components must already be partitioned by band and direct/diffuse
    stream. Broadband FSDS alone is insufficient. All patch fluxes are per
    vegetated ground area, matching the normalized canopy-area convention.
    Bare and vegetated patch fractions must be combined by a later host driver.
    The night branch requires zero incoming shortwave. Geometry/counts must
    be the same inputs used to compute radiation.
    """
    direct,diffuse = jnp.asarray(direct_shortwave),jnp.asarray(diffuse_shortwave)
    if direct.ndim<1 or diffuse.ndim<1 or direct.shape[-1]!=2 or diffuse.shape[-1]!=2:
        raise ValueError('shortwave inputs require a final VIS/NIR band axis of length two')
    def flux(coefficients):
        return coefficients[...,0,:]*direct+coefficients[...,1,:]*diffuse
    reflected = flux(radiation.albedo)
    canopy_absorbed = flux(radiation.canopy_absorption)
    ground_absorbed = flux(radiation.ground_absorption)
    counted = jnp.arange(inputs.exposed_lai.shape[-1]) < inputs.nrad[...,None]
    lai = jnp.where(counted,inputs.exposed_lai,0.)
    crown = jnp.where(counted,inputs.canopy_area,0.)
    fraction = radiation.sunlit_fraction
    leaf_area = (lai*crown)[...,None]*jnp.stack((fraction,1.-fraction),axis=-1)
    absorbed = (radiation.leaf_absorption[...,0,:]*direct[...,0,None,None,None,None]
                +radiation.leaf_absorption[...,1,:]*diffuse[...,0,None,None,None,None])
    leaf_par = absorbed_par_to_leaf(leaf_area,absorbed)
    valid = (radiation.valid & jnp.all(jnp.isfinite(direct)&(direct>=0.),axis=-1)
             & jnp.all(jnp.isfinite(diffuse)&(diffuse>=0.),axis=-1)
             & (jnp.asarray(initial_defaults,bool)|(inputs.coszen>0.) | jnp.all((direct==0.)&(diffuse==0.),axis=-1)))
    return ShortwaveFluxes(reflected,canopy_absorbed,ground_absorbed,
        direct+diffuse-reflected-canopy_absorbed-ground_absorbed,
        flux(radiation.raw_budget_error),leaf_area,absorbed,leaf_par,valid)


class PatchShortwaveFluxes(NamedTuple):
    reflected: jax.Array  # W/m2 patch ground
    canopy_absorbed: jax.Array
    ground_absorbed: jax.Array
    budget_error: jax.Array
    valid: jax.Array


def mix_patch_shortwave(vegetated,vegetated_fraction,direct,diffuse,bare_albedo_direct,bare_albedo_diffuse):
    """Area mix Norman's vegetated response with an explicit bare ground tile.

    Leaf PAR remains per leaf area and must not receive this factor. This
    boundary closes shortwave only; it does not mix longwave or turbulence.
    """
    f=jnp.asarray(vegetated_fraction)
    direct,diffuse,ad,af=jnp.broadcast_arrays(direct,diffuse,bare_albedo_direct,bare_albedo_diffuse)
    bare_reflected=direct*ad+diffuse*af
    incoming=direct+diffuse
    reflected=f[...,None]*vegetated.reflected+(1.-f[...,None])*bare_reflected
    canopy=f[...,None]*vegetated.canopy_absorbed
    ground=f[...,None]*vegetated.ground_absorbed+(1.-f[...,None])*(incoming-bare_reflected)
    valid=(vegetated.valid&jnp.isfinite(f)&(f>=0.)&(f<=1.)
        &jnp.all(jnp.isfinite(ad)&(ad>=0.)&(ad<=1.)&jnp.isfinite(af)&(af>=0.)&(af<=1.)
            &jnp.isfinite(direct)&(direct>=0.)&jnp.isfinite(diffuse)&(diffuse>=0.),axis=-1))
    return PatchShortwaveFluxes(reflected,canopy,ground,incoming-reflected-canopy-ground,valid)
