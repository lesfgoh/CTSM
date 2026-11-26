"""Pinned Patankar organic C/N transport, concurrent with reaction sources."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeophys.soil_thermal import tridiagonal_solve

# Fortran epsilon=1.e-30 is a default-real literal converted to r8.
SOURCE_EPSILON=1.0000000031710769e-30


class OrganicTransportGrid(NamedTuple):
    nodes: jax.Array  # N+1 actual nodes, including deeper ghost node, m
    interfaces: jax.Array  # N+2 actual edges, including zero top and ghost bottom
    thickness: jax.Array  # N physical decomposition-layer thicknesses, m


class OrganicMixingParameters(NamedTuple):
    diffusivity: jax.Array  # m2/s
    cryoturbation_diffusivity: jax.Array
    maximum_active_layer_depth: jax.Array  # threshold for cryoturbation, m
    maximum_cryoturbation_depth: jax.Array = 3.
    advection: jax.Array = 0.  # source som_adv_flux, m/s


class OrganicTransportCoefficients(NamedTuple):
    advection: jax.Array  # (..., N+1), before source floor/acceleration
    diffusivity: jax.Array
    valid: jax.Array


class TransportAcceleration(NamedTuple):
    value: jax.Array  # (..., pool)
    valid: jax.Array


class OrganicTransport(NamedTuple):
    concentration: jax.Array  # (..., layer, pool), after bedrock fold
    before_bedrock_fold: jax.Array
    transport_tendency: jax.Array  # source diagnostic BEFORE bedrock fold, concentration/s
    folded_mass: jax.Array  # (...,pool), mass/area moved to final soil layer
    advective_exchange: jax.Array  # mass/area; positive export
    diffusion_exchange: jax.Array  # source operator mismatch, positive export
    residual: jax.Array  # new + exchanges - old - source, mass/area
    matrix_residual: jax.Array
    lower: jax.Array  # (...,pool,N+2), includes both ghosts
    diagonal: jax.Array
    upper: jax.Array
    rhs: jax.Array
    solution: jax.Array
    effective_advection: jax.Array
    effective_diffusivity: jax.Array
    valid: jax.Array


def _grid_valid(grid):
    z=jnp.asarray(grid.nodes);edges=jnp.asarray(grid.interfaces);dz=jnp.asarray(grid.thickness)
    n=dz.size
    if dz.ndim!=1 or z.shape!=(n+1,) or edges.shape!=(n+2,):
        raise ValueError('common N-layer grid requires N+1 nodes and N+2 interfaces with ghost geometry')
    if n<1:raise ValueError('nonempty soil column required')
    return (jnp.all(jnp.isfinite(z))&jnp.all(jnp.diff(z)>0.)&jnp.all(jnp.isfinite(edges))
        &(edges[0]==0.)&jnp.all(jnp.diff(edges)>0.)&jnp.all((z>edges[:-1])&(z<edges[1:]))
        &jnp.all(jnp.isfinite(dz)&(dz>0.))&jnp.all(jnp.abs(dz-jnp.diff(edges)[:n])<1e-12))


def prepare_organic_transport(grid,active_layer,last_year_active_layer,bedrock_index,parameters):
    """Source bio/cryo/frozen mixing profile; bedrock_index is one based."""
    grid=OrganicTransportGrid(*(jnp.asarray(x) for x in grid))
    grid_valid=_grid_valid(grid);n=grid.thickness.size;p=parameters
    bedrock=jnp.asarray(bedrock_index)
    if not jnp.issubdtype(bedrock.dtype,jnp.integer):raise ValueError('integer bedrock index required')
    depth=jnp.maximum(active_layer,last_year_active_layer)
    end=jnp.minimum(p.maximum_cryoturbation_depth,grid.interfaces[jnp.clip(bedrock+1,1,n+1)])
    edges=grid.interfaces[1:];accessible=jnp.arange(1,n+2)<=bedrock[...,None]+1
    cryo=(depth>0.)&(depth<=p.maximum_active_layer_depth)
    linear=edges>=jnp.asarray(depth)[...,None]
    denom=end-depth
    ramp=jnp.maximum(jnp.asarray(p.cryoturbation_diffusivity)[...,None]*(1.-
        (edges-jnp.asarray(depth)[...,None])/jnp.where(denom!=0.,denom,1.)[...,None]),0.)
    cold=jnp.where(linear,ramp,jnp.asarray(p.cryoturbation_diffusivity)[...,None])
    diffusion=jnp.where(accessible&(jnp.asarray(depth)[...,None]>0.),
        jnp.where(cryo[...,None],cold,jnp.asarray(p.diffusivity)[...,None]),0.)
    advection=jnp.where(accessible&(~cryo[...,None])&(jnp.asarray(depth)[...,None]>0.),jnp.asarray(p.advection)[...,None],0.)
    valid=(grid_valid&jnp.isfinite(active_layer)&jnp.isfinite(last_year_active_layer)
        &(bedrock>=1)&(bedrock<=n)&jnp.where(cryo&jnp.any(accessible&linear,axis=-1),denom>0.,True))
    for value in p:valid=valid&jnp.isfinite(value)
    valid=(valid&(jnp.asarray(p.diffusivity)>=0.)&(jnp.asarray(p.cryoturbation_diffusivity)>=0.)
        &(jnp.asarray(p.maximum_active_layer_depth)>=0.)&(jnp.asarray(p.maximum_cryoturbation_depth)>0.))
    return OrganicTransportCoefficients(advection,diffusion,valid)


def transport_acceleration(pool_factors,latitude,*,accelerated=False):
    """Source transport acceleration; retains near-one factors without geography."""
    factor=jnp.asarray(pool_factors);lat=jnp.asarray(latitude)
    if factor.ndim<1:raise ValueError('explicit pool factors required')
    value=factor if accelerated else jnp.ones_like(factor)
    geographic=1.+50./(1.+jnp.exp(-.15*(jnp.abs(lat)-60.)))
    value=jnp.where(jnp.abs(value-1.)>1e-6,value*geographic[...,None],value)
    valid=(jnp.all(jnp.isfinite(value)&(value>0.),axis=-1)&jnp.isfinite(lat)&(jnp.abs(lat)<=90.))
    return TransportAcceleration(value,valid)


def organic_transport(concentration,source_increment,grid,coefficients,bedrock_index,timestep,*,spinup_multiplier=1.):
    """Ordinary non-matrix source transport for non-CWD pools, including bedrock.

    Concentrations/source increments use (...,layer,pool), e.g. g/m3 and
    g/m3/timestep. Signed advection and the asymmetric below-bedrock source
    operator are preserved, with independent exchange journals. No negative
    reaction-only intermediate is required to be positive before this solve.
    Final concentrations, solve and mass journals must all validate. This
    does not apply precision control or commit a host checkpoint.
    """
    grid=OrganicTransportGrid(*(jnp.asarray(x) for x in grid))
    grid_valid=_grid_valid(grid);old=jnp.asarray(concentration);source=jnp.asarray(source_increment)
    n=grid.thickness.size
    if old.ndim<2 or old.shape[-2]!=n or source.shape!=old.shape:raise ValueError('matching layer/pool concentration and source axes required')
    if coefficients.advection.shape[-1:]!=(n+1,) or coefficients.diffusivity.shape[-1:]!=(n+1,):
        raise ValueError('transport coefficients require N+1 layers including ghost')
    bedrock=jnp.asarray(bedrock_index)
    if not jnp.issubdtype(bedrock.dtype,jnp.integer):raise ValueError('integer bedrock index required')
    dt=jnp.asarray(timestep);duration=jnp.where(dt>0.,dt,1.)[...,None,None]
    multiplier=jnp.broadcast_to(spinup_multiplier,old.shape[:-2]+old.shape[-1:])
    adv=coefficients.advection[...,None,:]*multiplier[...,None]
    diff=coefficients.diffusivity[...,None,:]*multiplier[...,None]
    adv=jnp.where(jnp.abs(coefficients.advection[...,None,:])*multiplier[...,None]<SOURCE_EPSILON,SOURCE_EPSILON,adv)
    diff=jnp.where(jnp.abs(coefficients.diffusivity[...,None,:])*multiplier[...,None]<SOURCE_EPSILON,SOURCE_EPSILON,diff)
    nodes=grid.nodes;edges=grid.interfaces;dznode=jnp.concatenate((nodes[:1],jnp.diff(nodes)))
    wm=(edges[1:n+1]-nodes[:-1])/dznode[1:]
    wp=(nodes[1:]-edges[1:n+1])/dznode[1:]
    def harmonic(a,b,w):
        denom=(1.-w)/jnp.where(a>0.,a,1.)+w/jnp.where(b>0.,b,1.)
        return jnp.where((a>0.)&(b>0.),1./jnp.where(denom!=0.,denom,1.),0.)
    dm=harmonic(diff[...,1:],diff[...,:-1],wm)/dznode[1:]
    dp=harmonic(diff[...,:-1],diff[...,1:],wp)/dznode[1:]
    zero=jnp.zeros_like(diff[...,:1])
    dm=jnp.concatenate((zero,dm),axis=-1);dp=jnp.concatenate((dp,zero),axis=-1)
    bottom=jnp.arange(1,n+2)>=bedrock[...,None]+1
    dp=jnp.where(bottom[...,None,:],dm,dp)
    fm=adv;fp=jnp.concatenate((adv[...,1:],zero),axis=-1)
    fp=jnp.where(bottom[...,None,:],0.,fp)
    pem=jnp.where(jnp.arange(n+1)==0,0.,fm/jnp.where(dm!=0.,dm,1.))
    pep=fp/jnp.where(dp!=0.,dp,1.)
    # Equivalent source max(0,(1-.1*abs(Pe))**5); clamp first avoids inactive overflow in AD.
    limiter=lambda pe:jnp.maximum(0.,1.-.1*jnp.abs(pe))**5
    ld=dm*limiter(pem);ud=dp*limiter(pep)
    la=jnp.maximum(fm,0.);ua=jnp.maximum(-fp,0.)
    lower_physical=-(ld+la)[...,:n];upper_physical=-(ud+ua)[...,:n]
    ap0=grid.thickness/duration
    diagonal_physical=-lower_physical-upper_physical+ap0
    old_t=jnp.moveaxis(old,-1,-2);source_t=jnp.moveaxis(source,-1,-2)
    old_coefficient=jnp.broadcast_to(ap0,old_t.shape).at[...,0].add(-adv[...,0])
    rhs_physical=source_t*grid.thickness/duration+old_coefficient*old_t
    one=jnp.ones_like(rhs_physical[...,:1]);z=jnp.zeros_like(one)
    lower=jnp.concatenate((z,lower_physical,-one),axis=-1)
    diagonal=jnp.concatenate((one,diagonal_physical,one),axis=-1)
    upper=jnp.concatenate((-one,upper_physical,z),axis=-1)
    rhs=jnp.concatenate((z,rhs_physical,z),axis=-1)
    solution=tridiagonal_solve(lower,diagonal,upper,rhs)
    before=solution[...,1:-1]
    below=jnp.arange(n)>=bedrock[...,None]
    folded=jnp.sum(jnp.where(below[...,None,:],before*grid.thickness,0.),axis=-1)
    target=jnp.clip(bedrock-1,0,n-1)
    fold_to=jax.nn.one_hot(target,n)
    # Source folds each deeper layer serially, multiplying by dz_j/dz_bed
    # before adding to the last soil layer. Do not replace with sum/dz_bed.
    def fold(k,values):
        amount=jnp.where((k>=bedrock)[...,None],before[...,k]*
            (grid.thickness[k]/grid.thickness[target])[...,None],0.)
        values=values+fold_to[...,None,:]*amount[...,None]
        zero_here=(jnp.arange(n)==k)&(k>=bedrock[...,None])
        return jnp.where(zero_here[...,None,:],0.,values)
    final=jax.lax.fori_loop(0,n,fold,before)
    tendency=(before-(old_t+source_t))/duration
    jump=before[...,1:]-before[...,:-1]
    advective=(adv[...,0]*old_t[...,0]-jnp.sum((ua[...,:n-1]-la[...,1:n])*jump,axis=-1))*dt[...,None]
    diffusion=-jnp.sum((ud[...,:n-1]-ld[...,1:n])*jump,axis=-1)*dt[...,None]
    residual=jnp.sum((final-old_t-source_t)*grid.thickness,axis=-1)+advective+diffusion
    product=diagonal*solution
    product=product.at[...,1:].add(lower[...,1:]*solution[...,:-1])
    product=product.at[...,:-1].add(upper[...,:-1]*solution[...,1:])
    matrix_residual=jnp.max(jnp.abs(product-rhs),axis=-1)
    valid=(grid_valid&coefficients.valid&(bedrock>=1)&(bedrock<=n)&jnp.isfinite(dt)&(dt>0.)
        &jnp.all(jnp.isfinite(old)&(old>=0.)&jnp.isfinite(source),axis=(-2,-1))
        &jnp.all(jnp.isfinite(coefficients.advection)&jnp.isfinite(coefficients.diffusivity)
            &(coefficients.diffusivity>=0.),axis=-1)
        &jnp.all(jnp.isfinite(multiplier)&(multiplier>0.),axis=-1)
        &jnp.all(jnp.isfinite(final)&(final>=0.),axis=(-2,-1))
        &jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<1e-9),axis=-1)
        &jnp.all(jnp.isfinite(matrix_residual)&(matrix_residual<1e-10*(1.+jnp.max(jnp.abs(rhs),axis=-1))),axis=-1))
    return OrganicTransport(jnp.moveaxis(final,-1,-2),jnp.moveaxis(before,-1,-2),jnp.moveaxis(tendency,-1,-2),
        folded,advective,diffusion,residual,matrix_residual,lower,diagonal,upper,rhs,solution,adv,diff,valid)
