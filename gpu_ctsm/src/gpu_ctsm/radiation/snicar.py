"""SNICAR delta-Eddington adding-doubling on supplied mixed Mie properties.

Follows SnowSnicarMod's solver, including Gaussian integration, exponential
floor, optical-depth cutoff and its underflow/negative-absorption rules.
Lookup/mixing, broadband weighting and high-SZA correction are separate.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SnowSpectralFluxes(NamedTuple):
    albedo: jax.Array  # (...,stream=direct/diffuse,band)
    absorption: jax.Array  # (...,layer+underlying-ground,stream,band)
    raw_absorption: jax.Array  # before source max(0) underflow removal
    energy_residual: jax.Array  # (...,stream,band), before absorption underflow removal
    valid: jax.Array  # per patch, reject failure; discrete masks/cutoffs have conditional AD


_MU=(.9894009,.9445750,.8656312,.7554044,.6178762,.4580168,.2816036,.0950125)
_WEIGHT=(.0271525,.0622535,.0951585,.1246290,.1495960,.1691565,.1826034,.1894506)


def _layer(ts,ws,gs,mu):
    lm=jnp.sqrt(3.*(1.-ws)*(1.-ws*gs))
    ue=1.5*(1.-ws*gs)/lm
    floor=jnp.exp(jnp.asarray(-10.,dtype=ts.dtype))
    ext=jnp.maximum(floor,jnp.exp(-lm*ts))
    ne=(ue+1.)**2/ext-(ue-1.)**2*ext
    r0=(ue*ue-1.)*(1./ext-ext)/ne
    t0=4.*ue/ne
    def direct_at(angle):
        trn=jnp.maximum(floor,jnp.exp(-ts/angle))
        den=1.-lm*lm*angle*angle
        alpha=.75*ws*angle*(1.+gs*(1.-ws))/den
        gamma=.5*ws*(1.+3.*gs*(1.-ws)*angle*angle)/den
        plus=alpha+gamma;minus=alpha-gamma
        r=plus*r0+minus*(t0*trn-1.)
        t=plus*t0+(minus*r0-plus+1.)*trn
        return r,t,trn
    rd,td,trn=direct_at(mu)
    # Preserve the source's separately written angular rdir/tdir formulas.
    angles=jnp.asarray(_MU,dtype=ts.dtype);weights=jnp.asarray(_WEIGHT,dtype=ts.dtype)
    trn_gauss=jnp.maximum(floor,jnp.exp(-ts/angles))
    den=1.-lm*lm*angles*angles
    alpha=.75*ws*angles*(1.+gs*(1.-ws))/den
    gamma=.5*ws*(1.+3.*gs*(1.-ws)*angles*angles)/den
    plus=alpha+gamma;minus=alpha-gamma
    rg=plus*r0+minus*t0*trn_gauss-minus
    tg=plus*t0+minus*r0*trn_gauss-plus*trn_gauss+trn_gauss
    norm=jnp.sum(angles*weights)
    rf=jnp.sum(angles*rg*weights)/norm
    tf=jnp.sum(angles*tg*weights)/norm
    return jnp.stack((rd,rf,td,tf,trn))


def _band(tau,omega,g,mask,substrate,coszen):
    mu=jnp.maximum(coszen,.01)
    ts=(1.-omega*g*g)*tau
    ws=(1.-g*g)*omega/(1.-omega*g*g)
    gs=g/(1.+g)
    dtype=jnp.result_type(tau,1.)
    initial=jnp.array([1.,1.,1.,0.],dtype=dtype) # beam,total-direct,total-diffuse,down-reflection
    def forward(carry,data):
        beam,total,diff,down=carry
        t,w,a,present=data
        props=jax.lax.cond(present&(total>.001),lambda _:_layer(t,w,a,mu),
            lambda _:jnp.zeros(5,dtype=dtype),operand=None)
        # Padded layers are transparent identities; source opacity-skipped
        # physical layers retain all-zero coefficients.
        props=jnp.where(present,props,jnp.array([0.,0.,1.,1.,1.],dtype=dtype))
        rd,rf,td,tf,trn=props
        ref=1./(1.-down*rf)
        new=jnp.stack((beam*trn,beam*td+(total-beam+beam*rd*down)*ref*tf,
            diff*ref*tf,rf+tf*down*ref*tf))
        return new,(new,props)
    _,(interfaces,props)=jax.lax.scan(forward,initial,(ts,ws,gs,mask))
    interfaces=jnp.concatenate((initial[None,:],interfaces),axis=0)
    def backward(below,prop):
        rdir_below,rdif_below=below
        rd,rf,td,tf,trn=prop
        ref=1./(1.-rf*rdif_below)
        above=jnp.stack((rd+(trn*rdir_below+(td-trn)*rdif_below)*ref*tf,
            rf+tf*rdif_below*ref*tf))
        return above,above
    _,reflection=jax.lax.scan(backward,jnp.stack((substrate,substrate)),props,reverse=True)
    reflection=jnp.concatenate((reflection,jnp.array([[substrate,substrate]])),axis=0)
    beam,total,diff,down=[interfaces[:,i] for i in range(4)]
    rupdir,rupdif=reflection[:,0],reflection[:,1]
    ref=1./(1.-down*rupdif)
    netdir=beam+(total-beam)*(1.-rupdif)*ref-beam*rupdir*(1.-down)*ref
    netdif=diff*(1.-rupdif)*ref
    net=jnp.stack((netdir,netdif),axis=-1)
    net=jnp.where(net<1e-11,0.,net)
    raw=net[:-1]-net[1:]
    raw=jnp.where(mask[:,None],raw,0.)
    all_raw=jnp.concatenate((raw,net[-1:]),axis=0)
    absorption=jnp.maximum(all_raw,0.)
    albedo=reflection[0]
    residual=1.-albedo-jnp.sum(raw,axis=0)-net[-1]
    prefix=jnp.all(~mask[1:]|mask[:-1])
    valid=(prefix&jnp.isfinite(substrate)&(substrate>=0.)&(substrate<=1.)
        &jnp.isfinite(coszen)&(coszen>0.)&(coszen<=1.)
        &jnp.all(~mask|(jnp.isfinite(tau)&(tau>0.)&jnp.isfinite(omega)&(omega>=0.)&(omega<1.)
            &jnp.isfinite(g)&(g>=0.)&(g<1.)))
        &jnp.all(jnp.isfinite(albedo)&(albedo>=0.)&(albedo<=1.))
        &jnp.all(jnp.isfinite(all_raw))&jnp.all(raw>=-1e-5)&jnp.all(jnp.abs(residual)<=1e-5))
    return albedo,absorption,all_raw,residual,valid


def adding_doubling(tau,omega,asymmetry,substrate_albedo,coszen,*,active=True):
    """Source solver over (..., layer, band) raw mixed optical properties.

    Bands and patches are independent. Occupied layers form a prefix; pads
    may contain NaNs and return zero absorption. Optical inputs are before
    the source delta transform. The final absorption slot is underlying soil.
    This core requires positive sun; the SNICAR host wrapper handles night,
    no snow, unresolved fresh snow and broadband/high-SZA corrections.
    """
    tau,omega,asymmetry=jnp.broadcast_arrays(tau,omega,asymmetry)
    if tau.ndim<2 or min(tau.shape[-2:])<1:raise ValueError('optics require nonempty layer and band axes')
    nl,nb=tau.shape[-2:]
    substrate=jnp.asarray(substrate_albedo)
    if substrate.shape[-1:]!=(nb,):raise ValueError('substrate albedo must have the optical band axis')
    mask=jnp.asarray(active,bool)
    if mask.ndim==0:mask=jnp.full((nl,),mask)
    batch=jnp.broadcast_shapes(tau.shape[:-2],substrate.shape[:-1],jnp.shape(coszen),mask.shape[:-1])
    mask=jnp.broadcast_to(mask,batch+(nl,))
    def columns(value,fallback):
        value=jnp.broadcast_to(value,batch+(nl,nb))
        value=jnp.where(mask[...,None],value,fallback)
        return jnp.swapaxes(value,-1,-2).reshape((-1,nl))
    t,o,g=columns(tau,.1),columns(omega,.5),columns(asymmetry,.5)
    m=jnp.broadcast_to(mask[...,None,:],batch+(nb,nl)).reshape((-1,nl))
    a=jnp.broadcast_to(substrate,batch+(nb,)).reshape(-1)
    mu=jnp.broadcast_to(jnp.asarray(coszen)[...,None],batch+(nb,)).reshape(-1)
    albedo,absorption,raw,residual,valid=jax.vmap(_band)(t,o,g,m,a,mu)
    albedo=jnp.swapaxes(albedo.reshape(batch+(nb,2)),-1,-2)
    def layers(x):return jnp.moveaxis(x.reshape(batch+(nb,nl+1,2)),-3,-1)
    residual=jnp.swapaxes(residual.reshape(batch+(nb,2)),-1,-2)
    return SnowSpectralFluxes(albedo,layers(absorption),layers(raw),residual,
        jnp.all(valid.reshape(batch+(nb,)),axis=-1))
