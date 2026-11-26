"""Source CombineSnowLayers low-ice elimination and pack collapse receipts.

Transfers are explicit outputs, not implicit changes to soil or pond stores.
Source temperature/radius retention in low-ice elimination is preserved;
its internal snow-energy change is a diagnostic, never silently repaired.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .snow_topology import SnowTopologyState,_energy


class SnowRemoval(NamedTuple):
    state: SnowTopologyState
    soil_liquid: jax.Array
    soil_ice: jax.Array
    soil_enthalpy: jax.Array  # outgoing parcel energy, liquid reference, before receiver equilibration
    unresolved_ice: jax.Array
    unresolved_enthalpy: jax.Array
    unresolved_depth: jax.Array  # retained column depth when collapsed ice remains
    discarded_water: jax.Array  # source non-soil bottom/collapse branches
    discarded_enthalpy: jax.Array
    aerosol_removed: jax.Array  # eight extensive stores removed by source; not soil deposition
    eliminated: jax.Array
    collapsed: jax.Array
    internal_energy_change: jax.Array
    water_residual: jax.Array
    aerosol_residual: jax.Array
    valid: jax.Array


def _parcel(liquid,ice,temperature):
    return (4188.*liquid+2117.27*ice)*(temperature-273.15)-333700.*ice


def _remove(state,minimum,offset,lake,receiver):
    n=state.depth.size;count=jnp.sum(state.active)
    def iteration(_,carry):
        l,i,t,d,r,a,count,pos,soil_l,soil_i,soil_h,loss,loss_h,removed_a,eliminated=carry
        p=jnp.minimum(pos,n-1)
        remove=(pos<count)&(i[p]<=.01)
        def eliminate(values):
            l,i,t,d,r,a,count,pos,soil_l,soil_i,soil_h,loss,loss_h,removed_a,eliminated=values
            bottom=p==count-1
            nextp=jnp.minimum(p+1,n-1)
            parcel=_parcel(l[p],i[p],t[p])
            to_soil=bottom&receiver
            discard=bottom&~receiver
            soil_l=soil_l+jnp.where(to_soil,l[p],0.)
            soil_i=soil_i+jnp.where(to_soil,i[p],0.)
            soil_h=soil_h+jnp.where(to_soil,parcel,0.)
            loss=loss+jnp.where(discard,l[p]+i[p],0.)
            loss_h=loss_h+jnp.where(discard,parcel,0.)
            removed_a=removed_a+jnp.where(bottom,a[p],0.)
            # Source deliberately leaves receiving T and radius unchanged.
            l=l.at[nextp].add(jnp.where(bottom,0.,l[p]))
            i=i.at[nextp].add(jnp.where(bottom,0.,i[p]))
            d=d.at[nextp].add(jnp.where(bottom,0.,d[p]))
            a=a.at[nextp].add(jnp.where(bottom,0.,a[p]))
            index=jnp.minimum(jnp.arange(n)+(jnp.arange(n)>=p),n-1)
            l,i,t,d,r=[v[index] for v in (l,i,t,d,r)];a=a[index]
            return l,i,t,d,r,a,count-1,pos,soil_l,soil_i,soil_h,loss,loss_h,removed_a,eliminated+1
        return jax.lax.cond(remove,eliminate,lambda x:(*x[:7],x[7]+1,*x[8:]),carry)
    zero=jnp.zeros((),dtype=state.liquid.dtype)
    l,i,t,d,r,a,count,_,sl,si,sh,loss,loss_h,removed_a,eliminated=jax.lax.fori_loop(0,n,iteration,
        (*state[:6],count,jnp.int32(0),zero,zero,zero,zero,zero,jnp.zeros(8,dtype=state.aerosol.dtype),jnp.int32(0)))
    active=jnp.arange(n)<count
    l,i,t,d,r=[jnp.where(active,x,0.) for x in (l,i,t,d,r)]
    a=jnp.where(active[:,None],a,0.)
    depth=jnp.sum(d);mass=jnp.sum(l+i)
    density=mass/jnp.where(depth>0,depth,1.)
    collapse=(depth>0)&jnp.where(lake,depth<minimum+offset,(depth<minimum)|(density<50.))
    collapse_liq=jnp.where(collapse,jnp.sum(l),0.)
    collapse_ice=jnp.where(collapse,jnp.sum(i),0.)
    liquid_h=jnp.where(collapse,jnp.sum(4188.*l*(t-273.15)),0.)
    ice_h=jnp.where(collapse,jnp.sum(i*(2117.27*(t-273.15)-333700.)),0.)
    sl=sl+jnp.where(receiver,collapse_liq,0.)
    sh=sh+jnp.where(receiver,liquid_h,0.)
    loss=loss+jnp.where(receiver,0.,collapse_liq)
    loss_h=loss_h+jnp.where(receiver,0.,liquid_h)
    removed_a=removed_a+jnp.where(collapse,jnp.sum(a,axis=0),0.)
    remaining=SnowTopologyState(*[jnp.where(collapse,0.,v) for v in (l,i,t,d,r)],
        jnp.where(collapse,0.,a),active&~collapse)
    internal=_energy(remaining)+sh+ice_h+loss_h-_energy(state)
    return remaining,sl,si,sh,collapse_ice,ice_h,jnp.where(collapse&(collapse_ice>0),depth,0.),loss,loss_h,removed_a,eliminated,collapse,internal


def remove_snow_layers(state,minimum_depth,*,soil_receiver=True,lake=False,lake_offset=0.):
    """Low-ice elimination then source shallow/dilute pack-collapse decision.

    State depth is source dzsno (column mean on soil, local on lakes). Ordinary
    soil/crop/urban receive bottom liquid+ice and collapsed liquid; other
    landunits retain the source discarded-water branch explicitly. Collapsed
    ice and its depth are returned as an unresolved-store receipt. All active
    parcels' original energy is reported; applying receipts at a receiver's
    different temperature requires a separate, explicit equilibration stage.
    """
    n=jnp.shape(state.depth)[-1]
    if n<1 or jnp.shape(state.aerosol)[-2:]!=(n,8):raise ValueError('invalid snow/aerosol capacity')
    batch=jnp.broadcast_shapes(*(jnp.shape(x)[:-1] for x in state[:5]),jnp.shape(state.aerosol)[:-2],
        jnp.shape(state.active)[:-1],*(jnp.shape(x) for x in (minimum_depth,soil_receiver,lake,lake_offset)))
    active=jnp.broadcast_to(jnp.asarray(state.active,bool),batch+(n,))
    values=[jnp.broadcast_to(jnp.asarray(x),batch+(n,)) for x in state[:5]]
    aerosol=jnp.broadcast_to(jnp.asarray(state.aerosol),batch+(n,8))
    l,i,t,d,r=values
    valid=jnp.all(jnp.where(active,jnp.isfinite(l)&(l>=0)&jnp.isfinite(i)&(i>=0)&
        jnp.isfinite(t)&(t>0)&jnp.isfinite(d)&(d>=0)&((l+i==0)|(d>0))&jnp.isfinite(r)&(r>0),True),axis=-1)&\
        jnp.all(jnp.where(active[...,None],jnp.isfinite(aerosol)&(aerosol>=0),True),axis=(-2,-1))&\
        jnp.all(~active[...,1:]|active[...,:-1],axis=-1)
    old=SnowTopologyState(*[jnp.where(active,x,0.) for x in values],jnp.where(active[...,None],aerosol,0.),active)
    minimum,offset=[jnp.broadcast_to(jnp.asarray(x),batch) for x in (minimum_depth,lake_offset)]
    lake,receiver=[jnp.broadcast_to(jnp.asarray(x,bool),batch) for x in (lake,soil_receiver)]
    valid=valid&jnp.isfinite(minimum)&(minimum>0)&jnp.isfinite(offset)&(offset>=0)
    flat=SnowTopologyState(*[x.reshape((-1,n)) for x in old[:5]],old.aerosol.reshape((-1,n,8)),active.reshape((-1,n)))
    result,*diagnostics=jax.vmap(_remove)(flat,minimum.reshape(-1),offset.reshape(-1),lake.reshape(-1),receiver.reshape(-1))
    result=SnowTopologyState(*[x.reshape(batch+(n,)) for x in result[:5]],result.aerosol.reshape(batch+(n,8)),result.active.reshape(batch+(n,)))
    sl,si,sh,ui,uh,ud,loss,loss_h,removed_a,eliminated,collapsed,internal=[
        x.reshape(batch+((8,) if k==8 else ())) for k,x in enumerate(diagnostics)]
    water=jnp.sum(result.liquid+result.ice-old.liquid-old.ice,axis=-1)+sl+si+ui+loss
    aerosol_residual=jnp.sum(result.aerosol-old.aerosol,axis=-2)+removed_a
    valid=valid&jnp.isfinite(water)&(jnp.abs(water)<1e-8)&jnp.isfinite(internal)&\
        jnp.all(jnp.isfinite(aerosol_residual)&(jnp.abs(aerosol_residual)<1e-12),axis=-1)
    return SnowRemoval(result,sl,si,sh,ui,uh,ud,loss,loss_h,removed_a,eliminated,collapsed,internal,water,aerosol_residual,valid)
