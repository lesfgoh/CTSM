"""SNICAR five-band grain/aerosol optics, before delta scaling and RT."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from . import _snicar_constants as c


class OpticalTables(NamedTuple):
    ice_ssa: jax.Array  # stream, radius (30..1500 um), band
    ice_g: jax.Array
    ice_extinction: jax.Array
    aerosol_ssa: jax.Array  # eight species, band
    aerosol_g: jax.Array
    aerosol_extinction: jax.Array
    wavelength: jax.Array


class MixedSnowOptics(NamedTuple):
    tau: jax.Array  # (..., layer, stream, band)
    omega: jax.Array
    asymmetry: jax.Array
    ice_ssa: jax.Array  # after internal mixing
    ice_asymmetry: jax.Array  # shape correction precedes internal mixing
    rounded_radius: jax.Array  # (..., layer); source host NINT
    valid: jax.Array  # per column, false means do not commit


def optical_tables(data):
    """Convert the host reader's arrays to a device PyTree outside JIT."""
    return OpticalTables(*map(jnp.asarray,(*data.ice,*data.aerosol,data.wavelength)))


def _interp(x, edges, values):
    """Source linear interpolation with end-segment extrapolation.

    x: target bands; values: (...,parameter-band). Uses the lower segment
    at exact knots to match the source's first inclusive interval.
    """
    centers=(edges[:-1]+edges[1:])*.5
    index=jnp.clip(jnp.searchsorted(centers,x,side='left')-1,0,centers.size-2)
    fraction=(x-centers[index])/(centers[index+1]-centers[index])
    return (1.-fraction)*values[...,index]+fraction*values[...,index+1]


def mix_snow_optics(radius, liquid, ice, aerosol_concentration, tables, *,
                    shape, bc_internal, dust_internal, active=True,
                    shape_factor=0., aspect_ratio=0.):
    """Source table selection, shape corrections and internal/external mixing.

    Radius/liquid/ice: (...,layer), aerosol concentration: (...,layer,8)
    in kg aerosol/kg total snow water. Source host rounds radii to integer
    microns, so radius AD is zero within lookup cells. Shape is a static
    keyword. Other switches may be scalar dynamic booleans. Aerosols are
    zeroed for bands 4/5 exactly as in the five-band source.
    """
    if shape not in ('sphere','spheroid','hexagonal_plate','koch_snowflake'):
        raise ValueError('unknown SNICAR snow shape')
    if any(jnp.shape(v)!=(2,1471,5) for v in tables[:3]) or \
            any(jnp.shape(v)!=(8,5) for v in tables[3:6]) or jnp.shape(tables.wavelength)!=(5,):
        raise ValueError('expected five-band SNICAR tables')
    r,l,i,mask,fs,ar=jnp.broadcast_arrays(*map(jnp.asarray,
        (radius,liquid,ice,active,shape_factor,aspect_ratio)))
    mask=mask.astype(bool)
    if r.ndim<1 or r.shape[-1]<1:raise ValueError('snow optics require a nonempty layer axis')
    conc=jnp.broadcast_to(jnp.asarray(aerosol_concentration),r.shape+(8,))
    domain=jnp.isfinite(r)&jnp.isfinite(l)&jnp.isfinite(i)&(l>=0)&(i>=0)&(l+i>0)&\
        jnp.all(jnp.isfinite(conc)&(conc>=0),axis=-1)
    r=jnp.where(mask,r,54.);l=jnp.where(mask,l,0.);i=jnp.where(mask,i,1.)
    conc=jnp.where(mask[...,None],conc,0.)
    rounded=(jnp.sign(r)*jnp.floor(jnp.abs(r)+.5)).astype(jnp.int32)
    domain=domain&(rounded>=30)&(rounded<=1500)
    index=jnp.clip(rounded-30,0,1470)
    ssa,g,ext=[jnp.moveaxis(jnp.asarray(v)[:,index,:],0,-2) for v in tables[:3]]
    dtype=ssa.dtype
    def const(value):return jnp.asarray(value,dtype=dtype)
    wavelength=const(tables.wavelength)
    if shape!='sphere':
        defaultfs={'spheroid':.929,'hexagonal_plate':.788,'koch_snowflake':.712}[shape]
        defaultar=.5 if shape=='spheroid' else 2.5
        domain=domain&jnp.isfinite(fs)&jnp.isfinite(ar)&((fs==0)|((fs>0)&(fs<1)))&\
            ((ar==0)|((ar>.1)&(ar<20)))
        fs=jnp.where(mask&(fs!=0),fs,defaultfs)
        ar=jnp.where(mask&(ar!=0),ar,defaultar)
        diameter=rounded.astype(dtype)*2./(.544 if shape=='koch_snowflake' else 1.)
        cg=const(c.G_B0)*(fs[...,None]/.788)**const(c.G_B1)*diameter[...,None]**const(c.G_B2)
        if shape=='spheroid':
            gg=const(c.G_F07_C0)+const(c.G_F07_C1)*ar[...,None]+const(c.G_F07_C2)*ar[...,None]**2
        else:
            logar=jnp.log(ar[...,None])
            gg=const(c.G_F07_P0)+const(c.G_F07_P1)*logar+const(c.G_F07_P2)*logar**2
        cg=_interp(wavelength,const(c.G_WVL),cg)[...,None,:]
        gg=_interp(wavelength,const(c.G_WVL),gg)[...,None,:]
        g=(gg+.5*(1.-gg)/ssa)*cg
    g=jnp.minimum(.99,g)
    # Shape correction uses original ice SSA; BC and dust modify SSA later.
    bc=conc[...,0]
    usebc=jnp.asarray(bc_internal)&(bc>0)
    # Safe positive dust argument avoids undefined zero**fraction derivatives
    # in the unused zero-concentration branch.
    dust=jnp.sum(conc[...,4:],axis=-1)*1e6
    usedust=jnp.asarray(dust_internal)&(dust>0)
    bctmp=const(c.BCINT_D0)*(bc[...,None]*1e9*1.7/1.49+const(c.BCINT_D2))**const(c.BCINT_D1)
    categories=jnp.array([0]*2+[1]*9+[2]*5)
    m=const(c.BCINT_M)[categories];n=const(c.BCINT_N)[categories]
    logbc=jnp.log10(jnp.maximum(1.,(.045/.05)**m*(bctmp/(.1/.05)**m)**((.045/.1)**n)))
    enhancebc=jnp.clip(10.**_interp(wavelength,const(c.BCINT_WVL),logbc),1.,1e5)
    applybc=usebc[...,None]&(wavelength<=1.2)
    ssa=jnp.where(applybc[...,None,:],jnp.clip(1.-(1.-ssa)*enhancebc[...,None,:],.5,1.),ssa)
    dusttmp=const(c.DSTINT_A1)+const(c.DSTINT_A2)*jnp.where(usedust,dust,1.)[...,None]**const(c.DSTINT_A3)
    logdust=jnp.log10(jnp.maximum(1.,dusttmp))
    enhancedust=jnp.clip(10.**_interp(wavelength,const(c.DSTINT_WVL),logdust),1.,1e5)
    applydust=usedust[...,None]&(wavelength<=1.2)
    ssa=jnp.where(applydust[...,None,:],jnp.clip(1.-(1.-ssa)*enhancedust[...,None,:],.5,1.),ssa)
    aerosol_ext=jnp.broadcast_to(jnp.asarray(tables.aerosol_extinction),r.shape+(8,5))
    aerosol_ext=aerosol_ext.at[...,0,:].set(jnp.where(applybc,0.,aerosol_ext[...,0,:]))
    aerosol_ext=aerosol_ext.at[...,4:,:].set(jnp.where(applydust[...,None,:],0.,aerosol_ext[...,4:,:]))
    aer_tau=(l+i)[...,None,None]*conc[...,None]*aerosol_ext
    aer_tau=jnp.where(jnp.arange(5)<3,aer_tau,0.)
    aer_scatter=aer_tau*jnp.asarray(tables.aerosol_ssa)
    total_aer=jnp.sum(aer_tau,axis=-2)[...,None,:]
    scatter_aer=jnp.sum(aer_scatter,axis=-2)[...,None,:]
    g_aer=jnp.sum(aer_scatter*jnp.asarray(tables.aerosol_g),axis=-2)[...,None,:]
    snow_tau=(l+i)[...,None,None]*ext
    tau=snow_tau+total_aer
    scatter=scatter_aer+snow_tau*ssa
    omega=scatter/tau
    asymmetry=(g_aer+snow_tau*ssa*g)/scatter
    finite=jnp.all(jnp.isfinite(tau)&jnp.isfinite(omega)&jnp.isfinite(asymmetry)&
        (tau>0)&(omega>=0)&(omega<1)&(asymmetry>=0)&(asymmetry<1),axis=(-2,-1))
    valid=jnp.all(jnp.where(mask,domain&finite,True),axis=-1)&\
        jnp.all(~mask[...,1:]|mask[...,:-1],axis=-1)
    def masked(x):return jnp.where(mask[...,None,None],x,0.)
    return MixedSnowOptics(*map(masked,(tau,omega,asymmetry,ssa,g)),
                          jnp.where(mask,rounded,0),valid)
