"""Pinned SnowHydrology snow-layer division with grain and aerosol transfer.

This source topology path is separate from the legacy equal-depth remapper.
Water/aerosol masses and depth are column-area quantities (source dzsno),
with an explicit top-down active prefix and fixed capacity.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SnowTopologyState(NamedTuple):
    liquid: jax.Array
    ice: jax.Array
    temperature: jax.Array
    depth: jax.Array
    radius: jax.Array
    aerosol: jax.Array  # (...,layer,8), extensive kg/m2, never concentrations
    active: jax.Array


class SnowDivision(NamedTuple):
    state: SnowTopologyState
    splits: jax.Array
    spills: jax.Array
    water_residual: jax.Array
    energy_residual: jax.Array  # J/m2; liquid-reference enthalpy
    aerosol_residual: jax.Array
    valid: jax.Array


class SnowCombination(NamedTuple):
    state: SnowTopologyState
    merges: jax.Array
    water_residual: jax.Array
    energy_residual: jax.Array
    aerosol_residual: jax.Array
    valid: jax.Array


def _energy(state):
    return jnp.sum((2117.27*state.ice+4188.*state.liquid)*(state.temperature-273.15)-333700.*state.ice,axis=-1)


def _divide(state,bottom,upper,minimum_radius,offset):
    n=state.depth.size
    count=jnp.sum(state.active)
    def layer(k,carry):
        l,i,t,d,r,a,count,splits,spills=carry
        split=(k==count-1)&(d[k]>bottom[k]+2.*offset)
        def subdivide(values):
            l,i,t,d,r,a,count,splits,spills=values
            l=l.at[k].multiply(.5).at[k+1].set(l[k]*.5)
            i=i.at[k].multiply(.5).at[k+1].set(i[k]*.5)
            d=d.at[k].multiply(.5).at[k+1].set(d[k]*.5)
            a=a.at[k].multiply(.5).at[k+1].set(a[k]*.5)
            r=r.at[k+1].set(r[k])
            prev=jnp.maximum(k-1,0)
            denominator=(d[prev]+2.*d[k])*.5
            gradient=(t[prev]-t[k])/jnp.where(denominator>0,denominator,1.)
            candidate=t[k]-gradient*d[k]*.5
            use=(k>0)&(candidate<273.15)
            t=t.at[k+1].set(jnp.where(use,candidate,t[k]))
            t=t.at[k].add(jnp.where(use,gradient*d[k]*.5,0.))
            return l,i,t,d,r,a,count+1,splits+1,spills
        values=jax.lax.cond(split,subdivide,lambda x:x,(l,i,t,d,r,a,count,splits,spills))
        l,i,t,d,r,a,count,splits,spills=values
        spill=(k<count-1)&(d[k]>upper[k]+offset)
        def transfer(values):
            l,i,t,d,r,a,count,splits,spills=values
            excess=d[k]-upper[k]-offset
            fraction=excess/jnp.where(d[k]>0,d[k],1.)
            moved_l=l[k]*fraction;moved_i=i[k]*fraction;moved_a=a[k]*fraction
            remain=(upper[k]+offset)/jnp.where(d[k]>0,d[k],1.)
            l=l.at[k].multiply(remain);i=i.at[k].multiply(remain);a=a.at[k].multiply(remain)
            new_l=l[k+1]+moved_l;new_i=i[k+1]+moved_i
            old_mass=l[k+1]+i[k+1];moved_mass=moved_l+moved_i
            radius=jnp.clip((r[k+1]*old_mass+r[k]*moved_mass)/jnp.where(old_mass+moved_mass>0,old_mass+moved_mass,1.),minimum_radius,1500.)
            # Combo keeps the source liquid/ice phases and combines sensible
            # heat. It does not introduce another phase-equilibrium solve.
            capacity=4188.*new_l+2117.27*new_i
            temperature=273.15+((4188.*l[k+1]+2117.27*i[k+1])*(t[k+1]-273.15)+
                (4188.*moved_l+2117.27*moved_i)*(t[k]-273.15))/jnp.where(capacity>0,capacity,1.)
            l=l.at[k+1].set(new_l);i=i.at[k+1].set(new_i)
            t=t.at[k+1].set(temperature);r=r.at[k+1].set(radius)
            d=d.at[k].set(upper[k]+offset).at[k+1].add(excess)
            a=a.at[k+1].add(moved_a)
            return l,i,t,d,r,a,count,splits,spills+1
        return jax.lax.cond(spill,transfer,lambda x:x,values)
    initial=(*state[:6],count,jnp.int32(0),jnp.int32(0))
    l,i,t,d,r,a,count,splits,spills=jax.lax.fori_loop(0,n-1,layer,initial)
    active=jnp.arange(n)<count
    def masked(x):return jnp.where(active,x,0.)
    return SnowTopologyState(*map(masked,(l,i,t,d,r)),jnp.where(active[:,None],a,0.),active),splits,spills


def divide_snow_layers(state,bottom_maximum,upper_maximum,*,minimum_radius,lake_offset=0.):
    """Source DivideSnowLayers: split thick bottom nodes, spill upper excess.

    Thresholds have a capacity axis and are explicit namelist/source settings.
    lake_offset is source lsadz on lakes and zero on ordinary soil. The last
    capacity slot is never divided. Merged receiving radii use bounded mass
    weighting, while split radii are copied. Water tracers are not included;
    the eight source aerosol stores are carried as extensive quantities.
    """
    n=jnp.shape(state.depth)[-1]
    if n<1:raise ValueError('snow topology requires positive capacity')
    if jnp.shape(state.aerosol)[-2:]!=(n,8):raise ValueError('eight aerosol species required per layer')
    batch=jnp.broadcast_shapes(*(jnp.shape(x)[:-1] for x in state[:5]),
        jnp.shape(state.aerosol)[:-2],jnp.shape(state.active)[:-1],
        jnp.shape(bottom_maximum)[:-1],jnp.shape(upper_maximum)[:-1],
        jnp.shape(minimum_radius),jnp.shape(lake_offset))
    if jnp.shape(bottom_maximum)[-1:]!=(n,) or jnp.shape(upper_maximum)[-1:]!=(n,):
        raise ValueError('layer thresholds must match capacity')
    active=jnp.broadcast_to(jnp.asarray(state.active,bool),batch+(n,))
    values=[jnp.broadcast_to(jnp.asarray(x),batch+(n,)) for x in state[:5]]
    aerosol=jnp.broadcast_to(jnp.asarray(state.aerosol),batch+(n,8))
    l,i,t,d,r=values
    valid=jnp.all(jnp.where(active,jnp.isfinite(l)&(l>=0)&jnp.isfinite(i)&(i>=0)&(l+i>0)&
        jnp.isfinite(t)&(t>0)&jnp.isfinite(d)&(d>0)&jnp.isfinite(r)&(r>0),True),axis=-1)&\
        jnp.all(jnp.where(active[...,None],jnp.isfinite(aerosol)&(aerosol>=0),True),axis=(-2,-1))&\
        jnp.all(~active[...,1:]|active[...,:-1],axis=-1)
    old=SnowTopologyState(*[jnp.where(active,x,0.) for x in values],
        jnp.where(active[...,None],aerosol,0.),active)
    bottom,upper=[jnp.broadcast_to(jnp.asarray(x),batch+(n,)) for x in (bottom_maximum,upper_maximum)]
    minimum,offset=[jnp.broadcast_to(jnp.asarray(x),batch) for x in (minimum_radius,lake_offset)]
    valid=valid&jnp.all(jnp.isfinite(bottom)&(bottom>0)&jnp.isfinite(upper)&(upper>0),axis=-1)&\
        jnp.isfinite(minimum)&(minimum>0)&(minimum<=1500)&jnp.isfinite(offset)&(offset>=0)
    flat=SnowTopologyState(*[x.reshape((-1,n)) for x in old[:5]],old.aerosol.reshape((-1,n,8)),active.reshape((-1,n)))
    result,splits,spills=jax.vmap(_divide)(flat,bottom.reshape((-1,n)),upper.reshape((-1,n)),minimum.reshape(-1),offset.reshape(-1))
    result=SnowTopologyState(*[x.reshape(batch+(n,)) for x in result[:5]],
        result.aerosol.reshape(batch+(n,8)),result.active.reshape(batch+(n,)))
    water=jnp.sum(result.liquid+result.ice-old.liquid-old.ice,axis=-1)
    energy=_energy(result)-_energy(old)
    aerosol_residual=jnp.sum(result.aerosol-old.aerosol,axis=-2)
    valid=valid&jnp.isfinite(water)&(jnp.abs(water)<1e-8)&jnp.isfinite(energy)&(jnp.abs(energy)<1e-5)&\
        jnp.all(jnp.isfinite(aerosol_residual)&(jnp.abs(aerosol_residual)<1e-12),axis=-1)
    return SnowDivision(result,splits.reshape(batch),spills.reshape(batch),water,energy,aerosol_residual,valid)


def _combine_thin(state,minimum,offset):
    n=state.depth.size
    count=jnp.sum(state.active)
    def iteration(_,carry):
        l,i,t,d,r,a,count,pos,merges=carry
        p=jnp.minimum(pos,n-1)
        previous=jnp.maximum(p-1,0);following=jnp.minimum(p+1,n-1)
        neighbor=jnp.where(p==0,following,jnp.where(p==count-1,previous,
            jnp.where(d[previous]+d[p]<d[following]+d[p],previous,following)))
        mass=l[p]+i[p]
        thin=(d[p]<minimum[p]+offset)|(mass/jnp.where(d[p]>0,d[p],1.)<50.)
        merge=(count>1)&(pos<count)&thin
        def combine(values):
            l,i,t,d,r,a,count,pos,merges=values
            upper=jnp.minimum(p,neighbor);lower=jnp.maximum(p,neighbor)
            liq=l[lower]+l[upper];ice=i[lower]+i[upper]
            radius=(r[lower]*(l[lower]+i[lower])+r[upper]*(l[upper]+i[upper]))/jnp.where(liq+ice>0,liq+ice,1.)
            # Match Combo's liquid-reference cancellation and fixed phases.
            h=(2117.27*i[lower]+4188.*l[lower])*(t[lower]-273.15)+333700.*l[lower]
            h2=(2117.27*i[upper]+4188.*l[upper])*(t[upper]-273.15)+333700.*l[upper]
            capacity=2117.27*ice+4188.*liq
            temperature=273.15+(h+h2-333700.*liq)/jnp.where(capacity>0,capacity,1.)
            l=l.at[lower].set(liq);i=i.at[lower].set(ice)
            t=t.at[lower].set(temperature);r=r.at[lower].set(radius)
            d=d.at[lower].add(d[upper]);a=a.at[lower].add(a[upper])
            index=jnp.minimum(jnp.arange(n)+(jnp.arange(n)>=upper),n-1)
            l,i,t,d,r=[v[index] for v in (l,i,t,d,r)];a=a[index]
            return l,i,t,d,r,a,count-1,pos,merges+1
        return jax.lax.cond(merge,combine,lambda x:(*x[:7],x[7]+1,x[8]),carry)
    l,i,t,d,r,a,count,_,merges=jax.lax.fori_loop(0,n,iteration,(*state[:6],count,jnp.int32(0),jnp.int32(0)))
    active=jnp.arange(n)<count
    return SnowTopologyState(*[jnp.where(active,x,0.) for x in (l,i,t,d,r)],
        jnp.where(active[:,None],a,0.),active),merges


def combine_thin_snow_layers(state,minimum_depth,*,lake_offset=0.):
    """Source thin/dilute-layer merge stage of CombineSnowLayers.

    This stage follows the source low-ice elimination and pack-collapse stages;
    those transfers to soil/unresolved snow are not performed here. Adjacent
    choice, downward tie-breaking and scan order match the source. Radius is
    mass weighted without an extra clamp in this branch. Aerosols sum exactly.
    Threshold depths are column mean, with source lake lsadz supplied explicitly.
    """
    n=jnp.shape(state.depth)[-1]
    if n<1 or jnp.shape(state.aerosol)[-2:]!=(n,8):raise ValueError('invalid snow/aerosol capacity')
    if jnp.shape(minimum_depth)[-1:]!=(n,):raise ValueError('minimum depths must match capacity')
    batch=jnp.broadcast_shapes(*(jnp.shape(x)[:-1] for x in state[:5]),jnp.shape(state.aerosol)[:-2],
        jnp.shape(state.active)[:-1],jnp.shape(minimum_depth)[:-1],jnp.shape(lake_offset))
    active=jnp.broadcast_to(jnp.asarray(state.active,bool),batch+(n,))
    values=[jnp.broadcast_to(jnp.asarray(x),batch+(n,)) for x in state[:5]]
    aerosol=jnp.broadcast_to(jnp.asarray(state.aerosol),batch+(n,8))
    l,i,t,d,r=values
    valid=jnp.all(jnp.where(active,jnp.isfinite(l)&(l>=0)&jnp.isfinite(i)&(i>=0)&(l+i>0)&
        jnp.isfinite(t)&(t>0)&jnp.isfinite(d)&(d>0)&jnp.isfinite(r)&(r>0),True),axis=-1)&\
        jnp.all(jnp.where(active[...,None],jnp.isfinite(aerosol)&(aerosol>=0),True),axis=(-2,-1))&\
        jnp.all(~active[...,1:]|active[...,:-1],axis=-1)
    old=SnowTopologyState(*[jnp.where(active,x,0.) for x in values],jnp.where(active[...,None],aerosol,0.),active)
    minimum=jnp.broadcast_to(jnp.asarray(minimum_depth),batch+(n,))
    offset=jnp.broadcast_to(jnp.asarray(lake_offset),batch)
    valid=valid&jnp.all(jnp.isfinite(minimum)&(minimum>0),axis=-1)&jnp.isfinite(offset)&(offset>=0)
    flat=SnowTopologyState(*[x.reshape((-1,n)) for x in old[:5]],old.aerosol.reshape((-1,n,8)),active.reshape((-1,n)))
    result,merges=jax.vmap(_combine_thin)(flat,minimum.reshape((-1,n)),offset.reshape(-1))
    result=SnowTopologyState(*[x.reshape(batch+(n,)) for x in result[:5]],result.aerosol.reshape(batch+(n,8)),result.active.reshape(batch+(n,)))
    water=jnp.sum(result.liquid+result.ice-old.liquid-old.ice,axis=-1)
    energy=_energy(result)-_energy(old)
    aerosol_residual=jnp.sum(result.aerosol-old.aerosol,axis=-2)
    valid=valid&jnp.isfinite(water)&(jnp.abs(water)<1e-8)&jnp.isfinite(energy)&(jnp.abs(energy)<1e-5)&\
        jnp.all(jnp.isfinite(aerosol_residual)&(jnp.abs(aerosol_residual)<1e-12),axis=-1)
    return SnowCombination(result,merges.reshape(batch),water,energy,aerosol_residual,valid)
