"""Source CH groundwater recharge and pre-drainage water-table advancement."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .soil_hydraulics import hydraulics_valid
from .aquifer import specific_yield


def _table_layer(grid, depth):
    """Zero-based containing layer; n means below soil, source jwt convention."""
    n=grid.thickness.shape[0]
    return jnp.min(jnp.where(jnp.asarray(depth)[...,None]<=grid.interfaces[1:],
                            jnp.arange(n),n),axis=-1)


def _gather(values,index):
    values,index=jnp.broadcast_arrays(values,jnp.asarray(index)[...,None])
    return jnp.take_along_axis(values,index[...,:1],axis=-1)[...,0]


class GroundwaterRecharge(NamedTuple):
    rate: jax.Array  # mm/s positive downward across groundwater table
    unconstrained_rate: jax.Array
    table_layer: jax.Array  # source jwt: n below soil, 0 in top layer
    valid: jax.Array


def groundwater_recharge(grid,hydraulics,liquid_volume,matric_potential,
                         ice_impedance,water_table_depth,timestep,*,
                         below_soil_recharge=0.,minimum_suction=-1e8):
    """Port compute_qcharge with CH soil_hk and the source +/-10 mm/step cap.

    liquid_volume is m3/m3 and matric_potential is mm. These must come from the
    same flow proposal, rather than silently recomputing a different retention
    state. Below soil, preserve the supplied solved bottom flux as in the host.
    This diagnoses a flux; it does not remove water from a prognostic store.
    """
    poro,hk,suction,b,theta,psi,impedance=jnp.broadcast_arrays(
        *hydraulics,liquid_volume,matric_potential,ice_impedance)
    depth,dt,bottom,_=jnp.broadcast_arrays(water_table_depth,timestep,below_soil_recharge,
                                         jnp.zeros_like(theta[...,0]))
    n=grid.thickness.shape[0]
    layer=_table_layer(grid,depth)
    containing=jnp.minimum(layer,n-1)
    above=jnp.maximum(containing-1,0)
    sat=jnp.clip(_gather(theta,containing)/_gather(poro,containing),.01,1.)
    conductivity=_gather(impedance*hk,containing)*sat**(2.*_gather(b,containing)+3.)
    table_head=-_gather(suction,containing)-1000.*depth
    soil_head=jnp.maximum(minimum_suction,_gather(psi,above))-1000.*grid.centers[above]
    # Source uses default-real 1.e-3 (without _r8); preserve its binary32
    # rounded value when promoted into the double-precision denominator.
    top_offset=0.0010000000474974513
    distance=jnp.where(layer==0,1000.*(depth+top_offset),2000.*(depth-grid.centers[above]))
    raw=-conductivity*(table_head-soil_head)/jnp.where(distance>0.,distance,1.)
    rate=jnp.where(layer<n,jnp.clip(raw,-10./dt,10./dt),bottom)
    raw=jnp.where(layer<n,raw,bottom)
    valid=(grid.valid&hydraulics_valid(hydraulics)
        &jnp.isfinite(depth)&(depth>=0.)&jnp.isfinite(dt)&(dt>0.)
        &jnp.isfinite(bottom)&jnp.isfinite(minimum_suction)&(minimum_suction<0.)
        &jnp.all(jnp.isfinite(theta)&(theta>=0.)&jnp.isfinite(psi)
                 &jnp.isfinite(impedance)&(impedance>=0.)&(impedance<=1.),axis=-1)
        &((layer==n)|(distance>0.))&jnp.isfinite(rate)&jnp.isfinite(raw))
    return GroundwaterRecharge(rate,raw,layer,valid)


class WaterTableRecharge(NamedTuple):
    depth: jax.Array  # m, before baseflow/drainage
    aquifer_water_change: jax.Array  # mm; zero for a table initially within soil
    unresolved_recharge: jax.Array  # signed mm not represented by source update
    table_layer: jax.Array
    valid: jax.Array


def advance_water_table(grid,hydraulics,depth,recharge,timestep,minimum_specific_yield,*,source_boundaries=False):
    """Port SoilHydrologyMod.WaterTable's QCHARGE section.

    A within-soil qcharge is already represented by soil moisture evolution:
    only its table position changes here. Below soil, qcharge changes aquifer
    water as well. This function is not a complete water transaction.

    The source within-soil branch can leave recharge unresolved when rising
    beyond the surface or falling below the column. Expose that remainder
    and return invalid instead of silently declaring a complete update.
    By default boundary events are rejected for standalone use. The coupled
    source path sets source_boundaries=True: preserve the source depth and
    aquifer increment while retaining unresolved table-position recharge as
    a diagnostic. Such an event is not permission to discard physical water;
    the caller must check its complete soil/aquifer water and heat ledger.
    Source Drainage recomputes the containing layer after a deep-to-soil
    crossing; it does not perform an immediate extra storage handoff.
    """
    poro,hk,suction,b=jnp.broadcast_arrays(*hydraulics)
    depth,recharge,dt,minimum,_=jnp.broadcast_arrays(
        depth,recharge,timestep,minimum_specific_yield,jnp.zeros_like(poro[...,0]))
    old_depth=depth
    n=grid.thickness.shape[0]
    initial_layer=_table_layer(grid,depth)
    amount=recharge*dt
    sy_bottom=specific_yield(depth,poro[...,-1],suction[...,-1],b[...,-1],minimum)
    def rising(i,carry):
        z,left=carry
        k=n-1-i
        sy=specific_yield(z,poro[...,k],suction[...,k],b[...,k],minimum)
        active=(k<=initial_layer)&(left>0.)&(initial_layer<n)
        moved=jnp.where(active,jnp.maximum(0.,jnp.minimum(left,sy*(z-grid.interfaces[k])*1000.)),0.)
        return z-moved/(1000.*sy),left-moved
    def falling(k,carry):
        z,left=carry
        sy=specific_yield(z,poro[...,k],suction[...,k],b[...,k],minimum)
        active=(k>=initial_layer)&(left<0.)&(initial_layer<n)
        moved=jnp.where(active,jnp.minimum(0.,jnp.maximum(left,-sy*(grid.interfaces[k+1]-z)*1000.)),0.)
        remaining=left-moved
        new_z=jnp.where(remaining>=0.,z-moved/(1000.*sy),grid.interfaces[k+1])
        return jnp.where(active,new_z,z),remaining
    up,up_left=jax.lax.fori_loop(0,n,rising,(depth,jnp.maximum(amount,0.)))
    down,down_left=jax.lax.fori_loop(0,n,falling,(depth,jnp.minimum(amount,0.)))
    depth=jnp.where(amount>0.,up,down)
    unresolved=jnp.where(amount>0.,up_left,down_left)
    deep=initial_layer==n
    depth=jnp.where(deep,old_depth-amount/(1000.*sy_bottom),depth)
    unresolved=jnp.where(deep,0.,unresolved)
    aquifer_change=jnp.where(deep,amount,0.)
    valid=(grid.valid&hydraulics_valid(hydraulics)
        &jnp.isfinite(old_depth)&(old_depth>=0.)&jnp.isfinite(recharge)&jnp.isfinite(dt)&(dt>0.)
        &jnp.isfinite(minimum)&(minimum>0.)&jnp.all(minimum[...,None]<=poro,axis=-1)
        &jnp.isfinite(depth)&(depth>=0.)&jnp.isfinite(unresolved)
        &((jnp.abs(unresolved)<1e-10)|source_boundaries)
        &(~(deep&(depth<grid.interfaces[-1]))|source_boundaries))
    return WaterTableRecharge(depth,aquifer_change,unresolved,_table_layer(grid,depth),valid)
