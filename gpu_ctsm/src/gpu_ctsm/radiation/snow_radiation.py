"""Five-band SNICAR optical preparation, RT and broadband host branches."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .snow_optics import OpticalTables,optical_tables,mix_snow_optics
from .snicar import adding_doubling


class SnowRadiationTables(NamedTuple):
    optics: OpticalTables
    weights: jax.Array  # illumination stream, five bands


class SnowRadiation(NamedTuple):
    albedo: jax.Array  # (...,direct/diffuse,VIS/NIR)
    absorption: jax.Array  # (...,layer+ground,direct/diffuse,VIS/NIR)
    spectral_albedo: jax.Array  # (...,direct/diffuse,five bands), before SZA correction
    spectral_absorption: jax.Array  # (...,layer+ground,direct/diffuse,five bands)
    active: jax.Array  # effective prefix, includes fictitious unresolved layer
    unresolved: jax.Array
    energy_residual: jax.Array  # broadband after source SZA correction; zero outside RT branch
    physical_valid: jax.Array
    valid: jax.Array


def radiation_tables(data):
    return SnowRadiationTables(optical_tables(data),jnp.asarray(data.weights))


def snow_radiation(radius,liquid,ice,aerosol_concentration,active,total_snow,
                   substrate_albedo,coszen,tables,*,minimum_radius,shape,
                   bc_internal,dust_internal,validity_policy='strict',
                   shape_factor=0.,aspect_ratio=0.):
    """SNICAR ordinary underlying-surface boundary, positive or absent snow.

    Input layers are top-down with fixed capacity and a contiguous active
    prefix. Masses/SWE are kg/m2 per column, as in the host SNICAR arguments.
    Substrate has (...,direct/diffuse,VIS/NIR). Illumination-specific Mie
    tables are solved separately. No snow or night gives zero snow albedo;
    0<SWE<1e-30 under sunlight copies substrate with zero absorption, and
    SWE==1e-30 gives zero, preserving the source's strict comparisons.

    The source high-SZA correction can produce negative top-layer absorption
    and does not recheck it. 'source' preserves finite source outputs while
    reporting physical_valid=False; default 'strict' rejects such output.
    No driver state is committed by this pure function.
    """
    if validity_policy not in ('strict','source'):raise ValueError('unknown validity policy')
    r,l,i,m=jnp.broadcast_arrays(*map(jnp.asarray,(radius,liquid,ice,active)))
    if r.ndim<1 or r.shape[-1]<1:raise ValueError('snow radiation needs a layer axis')
    substrate=jnp.asarray(substrate_albedo)
    if substrate.shape[-2:]!=(2,2):raise ValueError('substrate needs stream,VIS/NIR axes')
    if jnp.shape(tables.weights)!=(2,5):raise ValueError('snow weights need two streams and five bands')
    n=r.shape[-1]
    batch=jnp.broadcast_shapes(r.shape[:-1],substrate.shape[:-2],jnp.shape(total_snow),jnp.shape(coszen))
    r,l,i,m=[jnp.broadcast_to(v,batch+(n,)) for v in (r,l,i,m)]
    m=m.astype(bool)
    total=jnp.broadcast_to(jnp.asarray(total_snow),batch)
    sun=jnp.broadcast_to(jnp.asarray(coszen),batch)
    substrate=jnp.broadcast_to(substrate,batch+(2,2))
    conc=jnp.broadcast_to(jnp.asarray(aerosol_concentration),batch+(n,8))
    rt=(sun>0)&(total>1e-30)
    tiny=(sun>0)&(total>0)&(total<1e-30)
    unresolved=rt&~jnp.any(m,axis=-1)
    # Fictitious snow layer uses fresh minimum radius but retains input aerosol
    # concentrations, just as source copies its aerosol array independently.
    effective=m.at[...,0].set(m[...,0]|unresolved)
    r=r.at[...,0].set(jnp.where(unresolved,minimum_radius,r[...,0]))
    l=l.at[...,0].set(jnp.where(unresolved,0.,l[...,0]))
    i=i.at[...,0].set(jnp.where(unresolved,total,i[...,0]))
    # Pure dummy column when RT is skipped prevents invalid unused snow state
    # from contaminating derivatives through the masked host branch.
    safe_mask=jnp.where(rt[...,None],effective,jnp.arange(n)==0)
    r=jnp.where(rt[...,None],r,54.)
    l=jnp.where(rt[...,None],l,0.)
    i=jnp.where(rt[...,None],i,1.)
    conc=jnp.where(rt[...,None,None],conc,0.)
    mixed=mix_snow_optics(r,l,i,conc,tables.optics,shape=shape,
        bc_internal=bc_internal,dust_internal=dust_internal,active=safe_mask,
        shape_factor=shape_factor,aspect_ratio=aspect_ratio)
    albedos=[];absorptions=[];valids=[]
    for stream in range(2):
        ground=jnp.where((rt|tiny)[...,None],substrate[...,stream,:],.2)
        spectral_ground=jnp.concatenate((ground[...,:1],jnp.repeat(ground[...,1:],4,axis=-1)),axis=-1)
        result=adding_doubling(mixed.tau[...,stream,:],mixed.omega[...,stream,:],
            mixed.asymmetry[...,stream,:],spectral_ground,jnp.where(rt,sun,.5),active=safe_mask)
        albedos.append(result.albedo[...,stream,:])
        absorptions.append(result.absorption[...,stream,:])
        valids.append(result.valid)
    spectral_albedo=jnp.stack(albedos,axis=-2)
    spectral_absorption=jnp.stack(absorptions,axis=-2)
    weights=jnp.asarray(tables.weights,dtype=spectral_albedo.dtype)
    def broadband(x):
        return jnp.stack((x[...,0],jnp.sum(x[...,1:]*weights[:,1:],axis=-1)/
                          jnp.sum(weights[:,1:],axis=-1)),axis=-1)
    albedo=broadband(spectral_albedo)
    absorption=broadband(spectral_absorption)
    mu=jnp.maximum(sun,.01)
    c1=.085730-.630883*mu+1.303723*mu*mu
    c0=1.467291-3.338043*mu+6.807489*mu*mu
    factor=c1*(jnp.log10(jnp.maximum(mixed.rounded_radius[...,0],1).astype(albedo.dtype))-6.)+c0
    adjustment=jnp.where(rt&(mu<.2588),albedo[...,0,1]*(factor-1.),0.)
    albedo=albedo.at[...,0,1].add(adjustment)
    absorption=absorption.at[...,0,0,1].add(-adjustment*jnp.sum(weights[0,1:]))
    albedo=jnp.where(rt[...,None,None],albedo,jnp.where(tiny[...,None,None],substrate,0.))
    absorption=jnp.where(rt[...,None,None,None],absorption,0.)
    residual=jnp.where(rt[...,None,None],1.-albedo-jnp.sum(absorption,axis=-3),0.)
    physical=jnp.all(jnp.isfinite(albedo)&(albedo>=0)&(albedo<=1),axis=(-2,-1))&\
        jnp.all(jnp.isfinite(absorption)&(absorption>=0),axis=(-3,-2,-1))&\
        jnp.all(jnp.abs(residual)<=1e-5,axis=(-2,-1))
    valid=jnp.isfinite(total)&(total>=0)&jnp.isfinite(sun)&(sun>=-1)&(sun<=1)&\
        jnp.where(rt,mixed.valid&valids[0]&valids[1],True)&\
        jnp.where(rt|tiny,jnp.all(jnp.isfinite(substrate)&(substrate>=0)&(substrate<=1),axis=(-2,-1)),True)
    valid=valid&jnp.all(jnp.isfinite(weights)&(weights>=0))&jnp.all(jnp.sum(weights[:,1:],axis=-1)>0)
    valid=valid&jnp.all(jnp.isfinite(albedo),axis=(-2,-1))&jnp.all(jnp.isfinite(absorption),axis=(-3,-2,-1))
    if validity_policy=='strict':valid=valid&physical
    return SnowRadiation(albedo,absorption,
        jnp.where(rt[...,None,None],spectral_albedo,0.),
        jnp.where(rt[...,None,None,None],spectral_absorption,0.),
        effective&rt[...,None],unresolved,residual,physical,valid)


def cold_snow_radiation(capacity,*,dtype=jnp.float64):
    """Source SurfaceAlbedoType cold snow-history and uninitialized factors.

    Snow history albedo is .6; layer absorption arrays remain source spval
    (1e36) until SurfaceAlbedo runs. The full allocated coefficient mask keeps
    those bottom-indexed sentinels for source SurfaceRadiation fallback; it
    does NOT describe physical snow layers. A clock must track initialization
    separately and never treat this as a completed physical SNICAR solve.
    Spectral/energy diagnostics are unavailable sentinels, not inferred data.
    """
    if capacity<1:raise ValueError('positive snow capacity required')
    fill=lambda shape:jnp.full(shape,1e36,dtype=dtype)
    return SnowRadiation(jnp.full((2,2),.6,dtype=dtype),fill((capacity+1,2,2)),
        fill((2,5)),fill((capacity+1,2,5)),jnp.ones(capacity,bool),jnp.asarray(False),
        fill((2,2)),jnp.asarray(False),jnp.asarray(True))
