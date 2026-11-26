"""FATES Norman shortwave scattering with explicit geometry and optics.

The implementation follows PatchNormanRadiation, including its crown-taper
recurrences, nine-angle quadrature, 50-iteration cap and albedo correction.
FP64 is required for comparisons. Canopy strata are physical, unpadded axes;
PFTs and leaf layers may be padded using nrad. Use vmap or leading batch axes
for independent sites, patches or ensemble members. Structural counts and
model branches are not differentiable.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class NormanInputs(NamedTuple):
    exposed_lai: jax.Array  # (..., canopy, PFT, leaf), m2 leaf/m2 crown
    exposed_sai: jax.Array  # same, m2 stem/m2 crown
    canopy_area: jax.Array  # same, normalized crown footprint fractions
    nrad: jax.Array  # (..., canopy, PFT), prefix counts excluding endpoint slot
    leaf_reflectance: jax.Array  # (..., PFT, band); band=VIS,NIR
    stem_reflectance: jax.Array
    leaf_transmittance: jax.Array
    stem_transmittance: jax.Array
    orientation: jax.Array  # (..., PFT), FATES xl
    clumping: jax.Array  # (..., PFT)
    ground_albedo_direct: jax.Array  # (..., band)
    ground_albedo_diffuse: jax.Array
    canopy_snow: jax.Array  # (...) snow-covered fraction of canopy surfaces
    coszen: jax.Array  # (...) cosine solar zenith


class NormanOutput(NamedTuple):
    sunlit_fraction: jax.Array  # (..., canopy, PFT, leaf)
    leaf_absorption: jax.Array  # (..., canopy, PFT, leaf, stream, sunshade)
    albedo: jax.Array  # (..., stream, band), stream=direct,diffuse
    canopy_absorption: jax.Array  # leaves + stems + canopy snow
    ground_absorption: jax.Array
    ground_direct: jax.Array  # unscattered direct at ground per incident stream
    ground_diffuse: jax.Array  # scattered/direct or incident diffuse at ground
    raw_budget_error: jax.Array  # BEFORE the original albedo correction
    albedo_correction: jax.Array
    converged: jax.Array  # (..., stream, band)
    iterations: jax.Array
    valid: jax.Array  # (...) source-numerical or strict validity, according to policy
    physical_valid: jax.Array  # strict physical/budget checks, independent of policy


_TAIL_RANKS = (3,3,3,2,2,2,2,2,1,1,1,1,0,0)


def norman_radiation(inputs: NormanInputs, *, validity_policy='strict') -> NormanOutput:
    """Normalized response to unit direct and diffuse light, in VIS and NIR.

    Top-stratum first-layer area must sum to one over occupied PFTs (the
    vegetated part of a patch); any lower stratum may have gaps. Crown area
    must be positive and nonincreasing within each counted PFT column. All
    inactive payloads may be NaN. Use zero counts for absent PFT columns.
    There must be at least one slot on each physical axis. Bare patches are
    handled explicitly. At coszen<=0, return the host driver's night defaults
    (albedo one, no absorption or transmission); apply zero incident light.

    By default valid=False marks invalid input, failure to converge, a raw
    budget error >0.15, or unphysical corrected fractions. With
    validity_policy='source', finite converged source results are allowed
    even when those additional physical checks fail; physical_valid still
    reports their outcome. Always inspect raw_budget_error: corrected closure
    alone does not demonstrate conservation of the solver. Source mode does
    not relax input-domain or convergence requirements.
    """
    if validity_policy not in ('strict','source'):
        raise ValueError('validity_policy must be strict or source')
    arrays = [jnp.asarray(x) for x in inputs]
    arrays = [a if i==3 else a.astype(jnp.result_type(a,1.)) for i,a in enumerate(arrays)]
    if any(x.ndim < rank for x,rank in zip(arrays,_TAIL_RANKS)):
        raise ValueError('Norman inputs have insufficient physical axes')
    nc,npft,nl = arrays[0].shape[-3:]
    if min(nc,npft,nl) < 1:
        raise ValueError('Norman canopy/PFT/leaf capacities must be nonempty')
    expected = ((nc,npft,nl),)*3 + ((nc,npft),) + ((npft,2),)*4 + ((npft,),)*2 + ((2,),)*2 + ((),)*2
    for value,rank,shape in zip(arrays,_TAIL_RANKS,expected):
        if rank and value.shape[-rank:] != shape:
            raise ValueError(f'expected physical shape {shape}, got {value.shape}')
    if not jnp.issubdtype(arrays[3].dtype,jnp.integer):
        raise ValueError('nrad must have integer dtype')
    batch = jnp.broadcast_shapes(*(x.shape[:-r] if r else x.shape for x,r in zip(arrays,_TAIL_RANKS)))
    flat = [jnp.broadcast_to(x,batch+shape).reshape((-1,)+shape)
            for x,shape in zip(arrays,expected)]
    result = jax.vmap(lambda x:_patch(x,validity_policy))(NormanInputs(*flat))
    return jax.tree_util.tree_map(lambda x: x.reshape(batch+x.shape[1:]),result)


def _patch(x,validity_policy):
    nc,npft,nl = x.exposed_lai.shape
    counts = jnp.clip(x.nrad,0,nl)
    counted = jnp.arange(nl) < counts[...,None]
    occupied = counts > 0
    lai = jnp.where(counted,x.exposed_lai,0.)
    sai = jnp.where(counted,x.exposed_sai,0.)
    weight = jnp.where(counted,x.canopy_area,0.)
    w = jnp.pad(weight,((0,0),(0,0),(0,1)))
    w0 = jnp.where(occupied,weight[...,0],1.)
    vai = lai+sai
    active_pft = jnp.any(occupied,axis=0)
    # Sanitize unused PFT parameters before nonlinear operations.
    def optics(a):
        return jnp.where(active_pft[:,None],a,0.)
    rho_l,rho_s,tau_l,tau_s = map(optics,(x.leaf_reflectance,x.stem_reflectance,
                                        x.leaf_transmittance,x.stem_transmittance))
    xl = jnp.where(active_pft,x.orientation,0.)
    clump = jnp.where(active_pft,x.clumping,1.)
    frac = jnp.where(vai>0.,lai/jnp.where(vai>0.,vai,1.),1.)
    rho = frac[...,None]*rho_l[None,:,None,:] + (1.-frac[...,None])*rho_s[None,:,None,:]
    tau = frac[...,None]*tau_l[None,:,None,:] + (1.-frac[...,None])*tau_s[None,:,None,:]
    rho = rho*(1.-x.canopy_snow)+jnp.array([.8,.55])*x.canopy_snow
    tau = tau*(1.-x.canopy_snow)+.01*x.canopy_snow
    absorption = 1.-rho-tau
    leaf_share = ((1.-x.canopy_snow)*frac[...,None]*(1.-rho_l-tau_l)[None,:,None,:]
                  / jnp.where(absorption!=0.,absorption,1.))
    phi1 = .5-.633*xl-.330*xl*xl
    phi2 = .877*(1.-2.*phi1)
    # sin(solar elevation) == coszen. Reducing the source's acos/sin chain
    # avoids an infinite AD derivative at zenith, while retaining its clamp.
    cosz = jnp.maximum(.001,x.coszen)
    k = clump*(phi1+phi2*cosz)/cosz
    angles = (5.+jnp.arange(9)*10.)*jnp.pi/180.
    angular_k = clump[:,None]*(phi1[:,None]+phi2[:,None]*jnp.sin(angles))/jnp.sin(angles)
    trdif = jnp.sum(jnp.exp(-vai[...,None]*angular_k[None,:,None,:])
                    *jnp.sin(angles)*jnp.cos(angles),axis=-1)*2.*(10.*jnp.pi/180.)
    trdif = jnp.where(counted,trdif,0.)
    change = jnp.where((w[...,1:]>0.) & (w[...,1:]<w[...,:-1]),w[...,:-1]-w[...,1:],0.)
    direct = jnp.zeros((nc,npft,nl+1),dtype=lai.dtype)
    fsun = jnp.zeros_like(lai)
    weighted_direct = jnp.zeros(nc,dtype=lai.dtype)
    weighted_sun = jnp.zeros(nc,dtype=lai.dtype)
    pidx = jnp.arange(npft)
    def endpoint(a,c):
        return a[pidx,counts[c]]

    for c in range(nc):
        incoming = jnp.array(1.,dtype=lai.dtype) if c==0 else weighted_direct[c-1]
        sun_in = jnp.array(1.,dtype=lai.dtype) if c==0 else weighted_sun[c-1]
        d = jnp.zeros((npft,nl+1),dtype=lai.dtype).at[:,0].set(jnp.where(occupied[c],incoming,0.))
        f = jnp.zeros((npft,nl),dtype=lai.dtype)
        cumulative = jnp.cumsum(vai[c],axis=-1)
        # Source advances half the first layer, then adds each full next layer.
        sun_depth = cumulative-.5*vai[c,:,0,None]
        def geometry(j,carry):
            d,f = carry
            prev = jnp.maximum(j-1,0)
            ratio = w[c,:,j]/w0[c]
            released = jnp.where((j>0)&(change[c,:,prev]>0.),
                d[:,j]*change[c,:,prev]/w0[c] + d[:,prev]*(w0[c]-w[c,:,prev])/w0[c],
                d[:,j]*(w0[c]-w[c,:,j])/w0[c])
            nxt = incoming*jnp.exp(-k*cumulative[:,j])*ratio+released
            d = d.at[:,j+1].set(jnp.where(counted[c,:,j],nxt,0.))
            base = sun_in*jnp.exp(-k*sun_depth[:,j])*ratio
            extra = jnp.where(change[c,:,prev]>0.,
                base*change[c,:,prev]/w0[c] + f[:,prev]*(w0[c]-w[c,:,prev])/w0[c],
                f[:,prev]*(w0[c]-w[c,:,j])/w0[c])
            f = f.at[:,j].set(jnp.where(counted[c,:,j],base+jnp.where(j>0,extra,0.),0.))
            return d,f
        d,f = jax.lax.fori_loop(0,nl,geometry,(d,f))
        direct = direct.at[c].set(d)
        fsun = fsun.at[c].set(f)
        weighted_direct = weighted_direct.at[c].set(jnp.sum(endpoint(d,c)*weight[c,:,0]))
        bottom_f = f[pidx,jnp.maximum(counts[c]-1,0)]
        weighted_sun = weighted_sun.at[c].set(jnp.sum(jnp.where(occupied[c],bottom_f,0.)*weight[c,:,0]))

    # Solve four independent forcing cases together: direct VIS/NIR, diffuse VIS/NIR.
    repeat = lambda a: jnp.concatenate((a,a),axis=-1)
    refl = repeat((1.-trdif[...,None])*rho)
    trans = repeat((1.-trdif[...,None])*tau+trdif[...,None])
    rho4,tau4 = repeat(rho),repeat(tau)
    albdir,albdif = repeat(x.ground_albedo_direct),repeat(x.ground_albedo_diffuse)
    beam = jnp.array([1.,1.,0.,0.],dtype=lai.dtype)
    diffuse = 1.-beam
    ratio = jnp.zeros((nc,npft,nl+1,4),dtype=lai.dtype)
    weighted_ratio = jnp.zeros((nc,4),dtype=lai.dtype)
    for c in range(nc-1,-1,-1):
        lower = albdif if c==nc-1 else weighted_ratio[c+1]
        r = ratio[c].at[pidx,counts[c]].set(jnp.where(occupied[c,:,None],lower,0.))
        def ratio_up(step,r):
            j = nl-1-step
            below = r[:,j+1]
            base = below*trans[c,:,j]**2/(1.-below*refl[c,:,j])+refl[c,:,j]
            val = base*weight[c,:,j,None]/w0[c,:,None] + below*(w0[c]-weight[c,:,j])[:,None]/w0[c,:,None]
            return r.at[:,j].set(jnp.where(counted[c,:,j,None],val,r[:,j]))
        r = jax.lax.fori_loop(0,nl,ratio_up,r)
        ratio = ratio.at[c].set(r)
        weighted_ratio = weighted_ratio.at[c].set(jnp.sum(r[:,0]*weight[c,:,0,None],axis=0))

    down = jnp.zeros_like(ratio)
    up = jnp.zeros_like(ratio)
    wd = jnp.zeros((nc,4),dtype=lai.dtype)
    wu = jnp.zeros_like(wd)
    for c in range(nc):
        incoming = diffuse if c==0 else wd[c-1]
        d = down[c].at[:,0].set(jnp.where(occupied[c,:,None],incoming,0.))
        def initial_down(j,d):
            prev = jnp.maximum(j-1,0)
            base = d[:,j]*trans[c,:,j]/(1.-refl[c,:,j]*ratio[c,:,j]) * (weight[c,:,j]/w0[c])[:,None]
            # This unusual parenthesization is present in the source initializer.
            extra = jnp.where(((j>0)&(change[c,:,prev]>0.))[:,None],
                d[:,j]*(change[c,:,prev]/w0[c])[:,None] + d[:,prev]*(w0[c]-weight[c,:,prev]/w0[c])[:,None],
                d[:,j]*((w0[c]-weight[c,:,j])/w0[c])[:,None])
            return d.at[:,j+1].set(jnp.where(counted[c,:,j,None],base+extra,0.))
        d = jax.lax.fori_loop(0,nl,initial_down,d)
        down = down.at[c].set(d)
        lower = jnp.sum(endpoint(d,c)*weight[c,:,0,None],axis=0)
        if c==nc-1 and nc>1:
            lower = lower+wd[c-1]*(1.-jnp.sum(weight[c,:,0]))
        wd = wd.at[c].set(lower)
    for c in range(nc-1,-1,-1):
        lower = albdif*endpoint(down[c],c) if c==nc-1 else jnp.broadcast_to(wu[c+1],(npft,4))
        u = up[c].at[pidx,counts[c]].set(jnp.where(occupied[c,:,None],lower,0.))
        def initial_up(step,u):
            j = nl-1-step
            taper = (ratio[c,:,j]*down[c,:,j]*(weight[c,:,j]/w0[c])[:,None]
                     +u[:,j+1]*trans[c,:,j]*(change[c,:,j]/w0[c])[:,None]
                     +u[:,j+1]*((w0[c]-weight[c,:,j])/w0[c])[:,None])
            normal = ratio[c,:,j]*down[c,:,j]*weight[c,:,j,None]+u[:,j+1]*(1.-weight[c,:,j,None])
            val = jnp.where((change[c,:,j]>0.)[:,None],taper,normal)
            return u.at[:,j].set(jnp.where(counted[c,:,j,None],val,u[:,j]))
        u = jax.lax.fori_loop(0,nl,initial_up,u)
        up = up.at[c].set(u)
        upper = jnp.sum(u[:,0]*weight[c,:,0,None],axis=0)
        if c==nc-1 and nc>1:
            gap = 1.-jnp.sum(weight[c,:,0])
            upper = upper+gap*(wd[c-1]*albdif+beam*weighted_direct[c-1]*albdir)
        wu = wu.at[c].set(upper)

    intercepted = direct[...,:-1,None]*(1.-jnp.exp(-vai*k[None,:,None]))[...,None]*beam
    def scatter_iteration(_,state):
        down,up,wd,wu,done,iterations = state
        old_down,old_up,old_wd,old_wu = down,up,wd,wu
        error = jnp.zeros(4,dtype=lai.dtype)
        for c in range(nc):
            incoming = diffuse if c==0 else wd[c-1]
            d = down[c].at[:,0].set(jnp.where(occupied[c,:,None],incoming,0.))
            def down_sweep(j,carry):
                d,error = carry
                prev = jnp.maximum(j-1,0)
                base = (d[:,j]*trans[c,:,j] + up[c,:,j+1]*refl[c,:,j] + intercepted[c,:,j]*tau4[c,:,j])
                base = base*(weight[c,:,j]/w0[c])[:,None]
                extra = jnp.where(((j>0)&(change[c,:,prev]>0.))[:,None],
                    d[:,j]*(change[c,:,prev]/w0[c])[:,None] + d[:,prev]*((w0[c]-weight[c,:,prev])/w0[c])[:,None],
                    d[:,j]*((w0[c]-weight[c,:,j])/w0[c])[:,None])
                value = jnp.where(counted[c,:,j,None],base+extra,d[:,j+1])
                error = jnp.maximum(error,jnp.max(jnp.abs(value-d[:,j+1]),axis=0))
                return d.at[:,j+1].set(value),error
            d,error = jax.lax.fori_loop(0,nl,down_sweep,(d,error))
            down = down.at[c].set(d)
            lower = jnp.sum(endpoint(d,c)*weight[c,:,0,None],axis=0)
            if c==nc-1 and nc>1:
                lower = lower+wd[c-1]*(1.-jnp.sum(weight[c,:,0]))
            wd = wd.at[c].set(lower)
        # Deliberately top-down, retaining the previous lower-stratum wu.
        for c in range(nc):
            lower = (endpoint(down[c],c)*albdif+beam*endpoint(direct[c],c)[:,None]*albdir
                     if c==nc-1 else jnp.broadcast_to(wu[c+1],(npft,4)))
            u = up[c].at[pidx,counts[c]].set(jnp.where(occupied[c,:,None],lower,0.))
            def up_sweep(step,carry):
                u,error = carry
                j = nl-1-step
                base = down[c,:,j]*refl[c,:,j]+intercepted[c,:,j]*rho4[c,:,j]+u[:,j+1]*trans[c,:,j]
                value = base*(weight[c,:,j]/w0[c])[:,None]+u[:,j+1]*((w0[c]-weight[c,:,j])/w0[c])[:,None]
                value = jnp.where(counted[c,:,j,None],value,u[:,j])
                error = jnp.maximum(error,jnp.max(jnp.abs(value-u[:,j]),axis=0))
                return u.at[:,j].set(value),error
            u,error = jax.lax.fori_loop(0,nl,up_sweep,(u,error))
            up = up.at[c].set(u)
            upper = jnp.sum(u[:,0]*weight[c,:,0,None],axis=0)
            if c==nc-1 and nc>1:
                upper = upper+(1.-jnp.sum(weight[c,:,0]))*(wd[c-1]*albdif+beam*weighted_direct[c-1]*albdir)
            wu = wu.at[c].set(upper)
        # Freeze each stream at the original stopping criterion, with a static
        # loop bound so reverse-mode differentiation remains available.
        return (jnp.where(done,old_down,down),jnp.where(done,old_up,up),
                jnp.where(done,old_wd,wd),jnp.where(done,old_wu,wu),
                done | (error<=1e-9),iterations+(~done).astype(jnp.int32))
    down,up,wd,wu,converged,iterations = jax.lax.fori_loop(
        0,50,scatter_iteration,(down,up,wd,wu,jnp.zeros(4,dtype=bool),jnp.zeros(4,dtype=jnp.int32)))
    absorbed_beam = weight[...,None]*intercepted*repeat(absorption)
    absorbed_diffuse = weight[...,None]*(down[...,:-1,:]+up[...,1:,:])*(1.-trdif[...,None])*repeat(absorption)
    absorbed_beam = jnp.where(counted[...,None],absorbed_beam,0.)
    absorbed_diffuse = jnp.where(counted[...,None],absorbed_diffuse,0.)
    canopy_absorption = jnp.sum(absorbed_beam+absorbed_diffuse,axis=(0,1,2))
    ground_d = jnp.sum(weight[-1,:,0,None]*beam*endpoint(direct[-1],nc-1)[:,None],axis=0)
    ground_i = jnp.sum(weight[-1,:,0,None]*endpoint(down[-1],nc-1),axis=0)
    if nc>1:
        gap = 1.-jnp.sum(weight[-1,:,0])
        ground_d = ground_d+gap*beam*weighted_direct[-2]
        ground_i = ground_i+gap*wd[-2]
    ground_absorption = ground_d*(1.-albdir)+ground_i*(1.-albdif)
    albedo = jnp.sum(up[0,:,0]*weight[0,:,0,None],axis=0)
    raw_error = 1.-(albedo+canopy_absorption+ground_absorption)
    correction = jnp.where(((jnp.abs(raw_error)>1e-9)&(jnp.abs(raw_error)<.15)) | (jnp.abs(raw_error)>.15),raw_error,0.)
    albedo = albedo+correction
    visible_diffuse = absorbed_diffuse[...,(0,2)]*leaf_share[...,0,None]
    visible_beam = absorbed_beam[...,(0,2)]*leaf_share[...,0,None]
    sun = visible_diffuse*fsun[...,None]+visible_beam
    shade = visible_diffuse*(1.-fsun[...,None])
    leaf_absorption = jnp.stack((sun,shade),axis=-1)

    # Validate physical data independently of the source's albedo repair.
    input_valid = jnp.all((x.nrad>=0)&(x.nrad<=nl))
    input_valid &= jnp.all(~counted | (jnp.isfinite(lai)&(lai>=0.)&jnp.isfinite(sai)&(sai>=0.)&jnp.isfinite(weight)&(weight>0.)))
    input_valid &= jnp.all(~counted[...,1:] | (weight[...,1:]<=weight[...,:-1]+1e-12))
    input_valid &= jnp.all(jnp.sum(weight[...,0],axis=-1)<=1.+1e-12)
    bare = ~jnp.any(occupied)
    input_valid &= bare | (jnp.abs(jnp.sum(weight[0,:,0])-1.)<1e-10)
    for r,t in ((rho_l,tau_l),(rho_s,tau_s)):
        input_valid &= jnp.all(~active_pft[:,None] | (jnp.isfinite(r)&jnp.isfinite(t)&(r>=0.)&(t>=0.)&(r+t<1.)))
    input_valid &= jnp.all(~active_pft | (jnp.isfinite(xl)&jnp.all(angular_k>0.,axis=-1)&(k>0.)&jnp.isfinite(clump)&(clump>0.)&(clump<=1.)))
    for a in (x.ground_albedo_direct,x.ground_albedo_diffuse):
        input_valid &= jnp.all(jnp.isfinite(a)&(a>=0.)&(a<=1.))
    input_valid &= jnp.isfinite(x.canopy_snow)&(x.canopy_snow>=0.)&(x.canopy_snow<=1.)
    input_valid &= jnp.isfinite(x.coszen)&(x.coszen>=-1.)&(x.coszen<=1.)
    bounded = lambda a: jnp.all(jnp.isfinite(a)&(a>=-1e-8)&(a<=1.+1e-8))
    physical_valid = (input_valid & jnp.all(converged) & jnp.all(jnp.abs(raw_error)<=.15)
             & bounded(albedo)&bounded(canopy_absorption)&bounded(ground_absorption)&bounded(fsun)
             & bounded(leaf_absorption)&bounded(ground_d)&bounded(ground_i))
    finite=lambda a:jnp.all(jnp.isfinite(a))
    source_valid=(input_valid&jnp.all(converged)&finite(raw_error)&finite(albedo)
        &finite(canopy_absorption)&finite(ground_absorption)&finite(fsun)
        &finite(leaf_absorption)&finite(ground_d)&finite(ground_i))
    valid=physical_valid if validity_policy=='strict' else source_valid
    result = NormanOutput(fsun,leaf_absorption,*(a.reshape(2,2) for a in
        (albedo,canopy_absorption,ground_absorption,ground_d,ground_i,raw_error,correction,converged,iterations)),valid,physical_valid)
    # Bare-ground and night are defined by the driver rather than the canopy routine.
    ground_albedo = jnp.stack((x.ground_albedo_direct,x.ground_albedo_diffuse))
    zero = jnp.zeros((2,2),dtype=lai.dtype)
    bare_result = NormanOutput(jnp.zeros_like(fsun),jnp.zeros_like(leaf_absorption),ground_albedo,zero,
        1.-ground_albedo,jnp.array([[1.,1.],[0.,0.]]),jnp.array([[0.,0.],[1.,1.]]),zero,zero,
        jnp.ones((2,2),dtype=bool),jnp.zeros((2,2),dtype=jnp.int32),input_valid,input_valid)
    night = bare_result._replace(albedo=jnp.ones_like(zero),ground_absorption=zero,ground_direct=zero,ground_diffuse=zero)
    choose = lambda condition,a,b: jax.tree_util.tree_map(lambda y,z:jnp.where(condition,y,z),a,b)
    return choose(x.coszen<=0.,night,choose(bare,bare_result,result))
