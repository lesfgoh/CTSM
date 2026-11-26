"""Non-VIC source saturated-zone drainage, with explicit sensible heat."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .aquifer import specific_yield
from .recharge import _table_layer
from .soil_hydraulics import hydraulics_valid
from ..state.soil import SoilState
from ..state.hydrology import AquiferState


class SaturatedBaseflow(NamedTuple):
    soil: SoilState  # may require the following source saturation redistribution
    aquifer: AquiferState
    baseflow: jax.Array  # requested source rate, mm/s; accept only valid proposals
    layer_removal: jax.Array  # mm, nonnegative
    aquifer_removal: jax.Array  # mm, nonnegative
    aquifer_to_soil: jax.Array  # mm, deep-branch storage above baseline
    enthalpy_flux: jax.Array  # W/m2, outgoing liquid at each donor temperature
    water_residual: jax.Array
    energy_residual: jax.Array  # J/m2
    requires_redistribution: jax.Array
    valid: jax.Array


def topographic_baseflow(grid,depth,ice_fraction,slope_degrees,decay_depth,ice_exponent):
    """Drainage non-VIC rsub_top: source depth-mean ice impedance and slope."""
    depth=jnp.asarray(depth)
    ice=jnp.broadcast_to(ice_fraction,jnp.broadcast_shapes(jnp.shape(ice_fraction),grid.thickness.shape))
    layer=_table_layer(grid,depth)
    # Source j=max(jwt,1)..n includes the layer above the containing layer.
    active=jnp.arange(grid.thickness.shape[0])>=jnp.maximum(layer-1,0)[...,None]
    thickness=jnp.sum(jnp.where(active,grid.thickness,0.),axis=-1)
    mean=jnp.sum(jnp.where(active,ice*grid.thickness,0.),axis=-1)/thickness
    rate=10.**(-ice_exponent*mean)*10.*jnp.sin(jnp.pi/180.*slope_degrees)*jnp.exp(-depth/decay_depth)
    valid=(grid.valid&jnp.isfinite(depth)&(depth>=0.)
        &jnp.all(jnp.isfinite(ice)&(ice>=0.)&(ice<=1.),axis=-1)
        &jnp.isfinite(slope_degrees)&(slope_degrees>=0.)&(slope_degrees<=90.)
        &jnp.isfinite(decay_depth)&(decay_depth>0.)&jnp.isfinite(ice_exponent)&(ice_exponent>=0.)
        &jnp.isfinite(rate)&(rate>=0.))
    return rate,valid


def saturated_baseflow(grid,soil,aquifer,hydraulics,rate,timestep,
                       minimum_specific_yield,aquifer_water_baseline,dry_heat_capacity):
    """Port Drainage's non-VIC RSUB_TOP removal before excess-water routing.

    Water is removed from each saturated soil layer using source CH yield,
    then from the aquifer if drainage deepens the table below soil. An
    initially deep table drains only the aquifer; any storage above its
    explicit baseline is then transferred to the bottom soil layer.

    Source assumptions are enforced, not repaired by clipping removal to
    available water. Unfunded drainage is invalid. A valid staging result can
    exceed soil pore capacity after the baseline transfer: callers must apply
    saturation redistribution/phase and check final physical validity.
    This does not include recharge or VIC/hillslope branches.
    """
    t,liquid,ice,poro,hk,suction,b,dry=jnp.broadcast_arrays(
        *soil,*hydraulics,dry_heat_capacity)
    depth,water,aqt,rate,dt,minimum,baseline,_=jnp.broadcast_arrays(
        aquifer.water_table_depth,aquifer.water,aquifer.temperature,rate,timestep,
        minimum_specific_yield,aquifer_water_baseline,jnp.zeros_like(liquid[...,0]))
    n=grid.thickness.shape[0]
    layer=_table_layer(grid,depth)
    deep=layer==n
    sy_bottom=specific_yield(depth,poro[...,-1],suction[...,-1],b[...,-1],minimum)
    def drain(k,carry):
        z,left,removed=carry
        sy=specific_yield(z,poro[...,k],suction[...,k],b[...,k],minimum)
        active=(k>=layer)&(left>0.)&~deep
        amount=jnp.where(active,jnp.maximum(0.,jnp.minimum(left,sy*(grid.interfaces[k+1]-z)*1000.)),0.)
        remaining=left-amount
        next_z=jnp.where(remaining<=0.,z+amount/(1000.*sy),grid.interfaces[k+1])
        return jnp.where(active,next_z,z),remaining,removed.at[...,k].set(amount)
    shape=jnp.broadcast_shapes(liquid.shape[:-1],depth.shape)
    removed=jnp.zeros(shape+(n,),dtype=jnp.result_type(liquid,1.))
    final_depth,left,removed=jax.lax.fori_loop(0,n,drain,(depth,rate*dt,removed))
    final_depth=final_depth+left/(1000.*sy_bottom)
    final_water=water-left
    transfer=jnp.where(deep,jnp.maximum(final_water-baseline,0.),0.)
    final_water=final_water-transfer
    remaining=liquid-removed
    old_energy=(dry+4188.*liquid+2117.27*ice)*(t-273.15)-333700.*ice
    energy=old_energy-4188.*removed*(t-273.15)
    remaining=remaining.at[...,-1].add(transfer)
    energy=energy.at[...,-1].add(4188.*transfer*(aqt-273.15))
    final_t=273.15+(energy+333700.*ice)/(dry+4188.*remaining+2117.27*ice)
    outgoing=4188.*(jnp.sum(removed*(t-273.15),axis=-1)+left*(aqt-273.15))
    mass_residual=jnp.sum(remaining-liquid,axis=-1)+final_water-water+rate*dt
    final_energy=(dry+4188.*remaining+2117.27*ice)*(final_t-273.15)-333700.*ice
    energy_residual=(jnp.sum(final_energy-old_energy,axis=-1)
        +4188.*(final_water-water)*(aqt-273.15)+outgoing)
    pore=1000.*(grid.thickness*poro-ice/917.)
    requires=jnp.any(remaining>pore+1e-10,axis=-1)
    valid=(grid.valid&hydraulics_valid(hydraulics)
        &jnp.isfinite(depth)&(depth>=0.)&jnp.isfinite(water)&(water>=0.)
        &jnp.isfinite(aqt)&(aqt>=273.15)&jnp.isfinite(rate)&(rate>=0.)&jnp.isfinite(dt)&(dt>0.)
        &jnp.isfinite(minimum)&(minimum>0.)&jnp.all(minimum[...,None]<=poro,axis=-1)
        &jnp.isfinite(baseline)&(baseline>=0.)&jnp.isfinite(final_water)&(final_water>=0.)
        &jnp.isfinite(final_depth)&(final_depth>=0.)&(final_depth<=80.)
        &jnp.all(jnp.isfinite(t)&(t>0.)&jnp.isfinite(liquid)&(liquid>=0.)&(liquid<=pore+1e-10)
                 &jnp.isfinite(ice)&(ice>=0.)&jnp.isfinite(dry)&(dry>0.)
                 &jnp.isfinite(remaining)&(remaining>=0.)&jnp.isfinite(final_t)&(final_t>0.),axis=-1)
        &jnp.isfinite(mass_residual)&(jnp.abs(mass_residual)<1e-9)
        &jnp.isfinite(energy_residual)&(jnp.abs(energy_residual)<1e-6))
    return SaturatedBaseflow(SoilState(final_t,remaining,ice),
        AquiferState(final_water,jnp.clip(final_depth,0.,80.),aqt),rate,removed,left,transfer,
        outgoing/dt,mass_residual,energy_residual,requires,valid)
