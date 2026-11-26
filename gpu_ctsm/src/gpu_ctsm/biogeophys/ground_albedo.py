"""Ordinary-soil SurfaceAlbedo/SurfaceRadiation laws with explicit snow RT input.

Snow spectral albedos must come from a declared RT model or prescribed data;
this module does not replace SNICAR with an empirical snow-aging formula.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SoilAlbedo(NamedTuple):
    value: jax.Array  # (..., VIS/NIR)
    valid: jax.Array


def soil_albedo(volumetric_water,color,*,classes=20):
    """Source SoilAlbedo ordinary-soil branch; color is one based.

    Water volume includes liquid/1000 + ice/917 per soil-layer thickness.
    Ice does not select the separate land-ice branch for ordinary soil.
    """
    if classes==8:
        wet=jnp.array([[.12,.24],[.11,.22],[.10,.20],[.09,.18],[.08,.16],[.07,.14],[.06,.12],[.05,.10]])
        dry=2.*wet
    elif classes==20:
        vis=jnp.array([.25,.23,.21,.20,.19,.18,.17,.16,.15,.14,.13,.12,.11,.10,.09,.08,.07,.06,.05,.04])
        wet=jnp.stack((vis,2.*vis),axis=-1)
        dry=jnp.stack((jnp.array([.36,.34,.32,.31,.30,.29,.28,.27,.26,.25,.24,.23,.22,.20,.18,.16,.14,.12,.10,.08]),
            jnp.array([.61,.57,.53,.51,.49,.48,.45,.43,.41,.39,.37,.35,.33,.31,.29,.27,.25,.23,.21,.16])),axis=-1)
    else:raise ValueError('soil color table must have 8 or 20 classes')
    color=jnp.asarray(color)
    if not jnp.issubdtype(color.dtype,jnp.integer):raise ValueError('soil color must be integer')
    water,color=jnp.broadcast_arrays(volumetric_water,color)
    index=jnp.clip(color-1,0,classes-1)
    increment=jnp.maximum(.11-.40*water,0.)
    value=jnp.minimum(wet[index]+increment[...,None],dry[index])
    valid=jnp.isfinite(water)&(water>=0.)&(water<=1.)&(color>=1)&(color<=classes)
    return SoilAlbedo(value,valid)


def soil_albedo_from_state(soil,grid,color,*,classes=20):
    """Source total water volume in the first soil layer, including ice."""
    liquid=soil.liquid[...,0];ice=soil.ice[...,0];dz=grid.thickness[0]
    out=soil_albedo(liquid/(1000.*dz)+ice/(917.*dz),color,classes=classes)
    valid=out.valid&jnp.isfinite(liquid)&(liquid>=0.)&jnp.isfinite(ice)&(ice>=0.)&jnp.isfinite(dz)&(dz>0.)
    return out._replace(valid=valid)


class GroundAlbedo(NamedTuple):
    soil_direct: jax.Array
    soil_diffuse: jax.Array
    snow_direct: jax.Array
    snow_diffuse: jax.Array
    snow_fraction: jax.Array  # source frac_sno_albedo, not flux fraction
    direct: jax.Array
    diffuse: jax.Array
    resolved_snow: jax.Array
    subgrid_fluxes: jax.Array
    valid: jax.Array


def ground_albedo(soil_direct,soil_diffuse,snow_direct,snow_diffuse,snow_fraction,*,
                  resolved_snow=True,subgrid_fluxes=True):
    """Source snow-fraction blend for ordinary soil, including its pond area.

    No independent pond-water albedo is applied to this source landunit.
    Snow-free unused snow albedos may be NaN; they are sanitized explicitly.
    """
    sd,si,nd,ni=jnp.broadcast_arrays(soil_direct,soil_diffuse,snow_direct,snow_diffuse)
    if sd.shape[-1:]!=(2,):raise ValueError('albedos require a VIS/NIR axis of length two')
    batch=jnp.broadcast_shapes(sd.shape[:-1],jnp.shape(snow_fraction),jnp.shape(resolved_snow),jnp.shape(subgrid_fluxes))
    sd,si,nd,ni=[jnp.broadcast_to(x,batch+(2,)) for x in (sd,si,nd,ni)]
    f=jnp.broadcast_to(snow_fraction,batch)
    # A zero cached snow fraction does not invalidate finite snow history:
    # resolved snow can appear before the next albedo update. Only sanitize
    # nonfinite padding that has no contribution to the cached optical mean.
    nd=jnp.where((f>0.)[...,None]|jnp.isfinite(nd),nd,sd)
    ni=jnp.where((f>0.)[...,None]|jnp.isfinite(ni),ni,si)
    direct=sd*(1.-f[...,None])+nd*f[...,None]
    diffuse=si*(1.-f[...,None])+ni*f[...,None]
    valid=jnp.isfinite(f)&(f>=0.)&(f<=1.)
    for x in (sd,si,nd,ni):valid &= jnp.all(jnp.isfinite(x)&(x>=0.)&(x<=1.),axis=-1)
    return GroundAlbedo(sd,si,nd,ni,f,direct,diffuse,jnp.asarray(resolved_snow,bool),
        jnp.asarray(subgrid_fluxes,bool),valid)


def cold_ground_albedo(*,subgrid_fluxes=True):
    """Selected SurfaceAlbedoType cold defaults: soil .2 and snow history .6."""
    # f=0 means no snow optical contribution yet; retain the source history .6.
    g=ground_albedo(jnp.full(2,.2),jnp.full(2,.2),jnp.full(2,.6),jnp.full(2,.6),0.,
        resolved_snow=False,subgrid_fluxes=subgrid_fluxes)
    return g._replace(snow_direct=jnp.full(2,.6),snow_diffuse=jnp.full(2,.6))


class GroundShortwave(NamedTuple):
    absorbed: jax.Array  # (...,soil/snow/pond), per tile area
    mean_absorbed: jax.Array  # per ground area, using optical snow fraction
    valid: jax.Array


def ground_shortwave(albedo,direct,diffuse,*,radiation=None):
    """SurfaceRadiation trd/tri and sabg_soil/snow; bare if radiation=None.

    The canopy-transmitted direct/diffuse streams retain multiple scattering
    from the normalized solve. Unresolved snow or disabled subgrid fluxes use
    the source common mean for all energy tiles. Resolved subgrid cases must
    still compare actual flux-area weighting to mean_absorbed at the caller.
    """
    direct,diffuse=jnp.broadcast_arrays(direct,diffuse)
    if direct.shape[-1:]!=(2,):raise ValueError('shortwave requires VIS/NIR bands')
    if radiation is None:td,ti=direct,diffuse
    else:
        td=radiation.ground_direct[...,0,:]*direct+radiation.ground_direct[...,1,:]*diffuse
        ti=radiation.ground_diffuse[...,0,:]*direct+radiation.ground_diffuse[...,1,:]*diffuse
    def absorb(ad,ai):return jnp.sum(td*(1.-ad)+ti*(1.-ai),axis=-1)
    soil=absorb(albedo.soil_direct,albedo.soil_diffuse)
    snow=absorb(albedo.snow_direct,albedo.snow_diffuse)
    mean=absorb(albedo.direct,albedo.diffuse)
    separate=albedo.resolved_snow&albedo.subgrid_fluxes
    soil=jnp.where(separate,soil,mean);snow=jnp.where(separate,snow,mean)
    valid=albedo.valid&jnp.all(jnp.isfinite(direct)&(direct>=0.)&jnp.isfinite(diffuse)&(diffuse>=0.),axis=-1)
    if radiation is not None:valid &= radiation.valid
    return GroundShortwave(jnp.stack((soil,snow,soil),axis=-1),mean,valid)
