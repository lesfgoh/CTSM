"""Ordinary-soil source snow activation/collapse and conservative transfers."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SnowState,SnowLayers
from ..state.soil import SoilState
from .unresolved_snow import bulk_snow,set_bulk_snow,decode_saturated_unresolved_snow,SnowPoreEquilibrium
from .phase_change import decode_enthalpy,enthalpy


class SnowLayerDecision(NamedTuple):
    activate: jax.Array
    collapse: jax.Array
    resolved: jax.Array
    column_depth: jax.Array
    density: jax.Array  # zero placeholder when density_defined is false
    density_defined: jax.Array
    valid: jax.Array


def snow_layer_decision(resolved_layers,snow_water,snow_fraction,covered_depth,minimum_depth):
    """Source ordinary-soil BuildFilter_SnowpackInitialized/CombineSnowLayers.

    resolved_layers is a nonnegative integer count (host -snl). Depth is
    metres over covered area, SWE is mm per column. minimum_depth is the
    explicit dzmin(1) configuration, not an inferred constant. Lake/urban
    alternatives and internal multi-layer neighbor merge rules are separate.
    """
    count,water,fraction,depth,minimum=jnp.broadcast_arrays(
        resolved_layers,snow_water,snow_fraction,covered_depth,minimum_depth)
    column_depth=fraction*depth
    density=jnp.where(column_depth>0.,water/jnp.where(column_depth>0.,column_depth,1.),0.)
    activate=(count==0)&(column_depth>=minimum)
    collapse=(count>0)&((water<=0.)|((depth>0.)&((column_depth<minimum)|(density<50.))))
    resolved=((count>0)&~collapse)|activate
    valid=(jnp.issubdtype(count.dtype,jnp.integer)&jnp.isfinite(water)&(water>=0.)
        &(count>=0)&jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.)
        &jnp.isfinite(depth)&(depth>=0.)&jnp.isfinite(minimum)&(minimum>0.)
        &jnp.isfinite(density)&((water>0.)|(depth==0.))
        &((count==0)|(water==0.)|(depth>0.)))
    return SnowLayerDecision(activate,collapse,resolved,column_depth,density,column_depth>0.,valid)


class SnowActivation(NamedTuple):
    state: SnowState | SnowLayers
    water_residual: jax.Array
    energy_residual: jax.Array
    valid: jax.Array


def activate_unresolved_snow(snow,mask):
    """Move pure unresolved ice to one explicit slot, conserving its enthalpy.

    The source mass initialization sets the new layer's ice to the unresolved
    store and liquid to zero. This transfer retains existing ice enthalpy;
    the host separately initializes layer T from min(Tair,Tfreeze). Resetting
    T is not performed here without an explicit compensating heat transfer.
    Caller commits the topology only after the source activation decision.
    """
    total=bulk_snow(snow)
    out=set_bulk_snow(snow,total,mask)
    final=bulk_snow(out)
    water=final.water-total.water;energy=final.enthalpy-total.enthalpy
    phase=decode_enthalpy(total.water,total.enthalpy)
    valid=(phase.valid&jnp.isfinite(total.water)&(total.water>=0.)&jnp.isfinite(total.enthalpy)
        &(total.enthalpy<=-333700.*total.water+1e-8)
        &jnp.isfinite(total.depth)&(total.depth>=total.water/917.-1e-12)
        &((total.water>0.)|(total.enthalpy==0.)))
    valid=jnp.where(mask,valid,True)&(jnp.abs(water)<1e-10)&(jnp.abs(energy)<1e-6)
    return SnowActivation(out,water,energy,valid)


class SnowCollapse(NamedTuple):
    snow: SnowState | SnowLayers
    soil: SoilState
    liquid_to_soil: jax.Array  # mm
    enthalpy_to_soil: jax.Array  # J/m2, liquid sensible heat
    requires_redistribution: jax.Array
    water_residual: jax.Array
    energy_residual: jax.Array
    valid: jax.Array


def collapse_snow_layers(snow,soil,top_dry_heat_capacity,mask,*,top_liquid_capacity=None):
    """Source ice-to-unresolved/liquid-to-soil transfer, with explicit heat.

    This is a staging operation: restore soil phase equilibrium and route
    saturation excess before accepting a complete land timestep. No liquid
    is clipped to pore capacity. Retained unresolved ice still needs thermal
    equilibration with top soil. Geometry stays at the source pack depth
    unless no ice remains. Internal snow layers collapse into the first slot.
    """
    m=jnp.asarray(mask,dtype=bool)
    layered=isinstance(snow,SnowLayers)
    raw=type(snow)(*(jnp.asarray(value) for value in snow))
    selected=m[...,None] if layered else m
    phase=decode_enthalpy(jnp.where(selected,raw.water,0.),jnp.where(selected,raw.enthalpy,0.))
    reduce=lambda value:jnp.sum(value,axis=-1) if layered else value
    liquid=reduce(phase.liquid);ice=reduce(phase.ice)
    liquid_energy=reduce(enthalpy(phase.temperature,phase.liquid,0.))
    ice_energy=reduce(enthalpy(phase.temperature,0.,phase.ice))
    depth=reduce(raw.depth)
    retained=SnowState(ice,ice_energy,jnp.where(ice>0.,depth,0.))
    final_snow=set_bulk_snow(raw,retained,m)
    top_t,top_l,top_i,dry,liquid,liquid_energy,m=jnp.broadcast_arrays(
        soil.temperature[...,0],soil.liquid[...,0],soil.ice[...,0],top_dry_heat_capacity,
        liquid,liquid_energy,m)
    safe_t=jnp.where(m,top_t,273.15)
    safe_l=jnp.where(m,top_l,0.);safe_i=jnp.where(m,top_i,0.);safe_dry=jnp.where(m,dry,1.)
    old_capacity=safe_dry+4188.*safe_l+2117.27*safe_i
    new_capacity=old_capacity+4188.*liquid
    new_t=273.15+(old_capacity*(safe_t-273.15)+liquid_energy)/new_capacity
    shape=top_t.shape+(soil.temperature.shape[-1],)
    t,l,i=(jnp.broadcast_to(value,shape) for value in soil)
    new_soil=SoilState(t.at[...,0].set(jnp.where(m,new_t,top_t)),l.at[...,0].add(liquid),i)
    old_bulk=bulk_snow(raw);new_bulk=bulk_snow(final_snow)
    water=new_bulk.water-old_bulk.water+new_soil.liquid[...,0]-top_l
    heat=(new_bulk.enthalpy-old_bulk.enthalpy
        +(dry+4188.*new_soil.liquid[...,0]+2117.27*top_i)*(new_soil.temperature[...,0]-273.15)
        -(dry+4188.*top_l+2117.27*top_i)*(top_t-273.15))
    geometry=(jnp.isfinite(raw.depth)&(raw.depth>=phase.ice/917.+phase.liquid/1000.-1e-12))
    phase_valid=jnp.all(phase.valid&geometry,axis=-1) if layered else phase.valid&geometry
    valid=(jnp.where(m,phase_valid&jnp.isfinite(dry)&(dry>0.)&jnp.isfinite(top_t)&(top_t>0.)
        &jnp.isfinite(top_l)&(top_l>=0.)&jnp.isfinite(top_i)&(top_i>=0.),True)
        &jnp.isfinite(water)&(jnp.abs(water)<1e-10)&jnp.isfinite(heat)&(jnp.abs(heat)<1e-6))
    redistribute=jnp.zeros_like(m)
    if top_liquid_capacity is not None:
        cap=jnp.asarray(top_liquid_capacity)
        redistribute=m&(new_soil.liquid[...,0]>cap)
        valid &= jnp.isfinite(cap)&(cap>=0.)
    return SnowCollapse(final_snow,new_soil,liquid,liquid_energy,redistribute,water,heat,valid)


class SnowCollapseEquilibrium(NamedTuple):
    snow: SnowState | SnowLayers
    soil: SoilState
    mask: jax.Array
    transfer: SnowCollapse
    equilibrium: SnowPoreEquilibrium
    water_residual: jax.Array
    energy_residual: jax.Array
    valid: jax.Array


def equilibrate_snow_collapse(snow,soil,top_dry_heat_capacity,mask,
        porosity,thickness,saturated_suction,exponent):
    """Complete the collapse transfer with shared CH phase and liquid excess.

    Returned excess liquid and snow melt must still enter surface routing.
    Their combined mass and enthalpy are included in these transfer ledgers.
    Solve phase and pore capacity jointly to include freezing expansion.
    """
    m=jnp.asarray(mask,dtype=bool)
    dry=jnp.asarray(top_dry_heat_capacity)
    transfer=collapse_snow_layers(snow,soil,dry,m)
    bulk=bulk_snow(transfer.snow)
    original=bulk_snow(snow)
    top=transfer.soil
    total=top.liquid[...,0]+top.ice[...,0]
    energy=enthalpy(top.temperature[...,0],top.liquid[...,0],top.ice[...,0],dry)+bulk.enthalpy
    phase=decode_saturated_unresolved_snow(jnp.where(m,total,0.),jnp.where(m,bulk.water,0.),
        jnp.where(m,energy,0.),jnp.where(m,dry,1.),jnp.where(m,porosity,.45),
        jnp.where(m,thickness,.05),jnp.where(m,saturated_suction,120.),jnp.where(m,exponent,4.))
    p=phase.phase
    new_soil=top._replace(
        temperature=top.temperature.at[...,0].set(jnp.where(m,p.temperature,top.temperature[...,0])),
        liquid=top.liquid.at[...,0].set(jnp.where(m,p.liquid,top.liquid[...,0])),
        ice=top.ice.at[...,0].set(jnp.where(m,p.ice,top.ice[...,0])))
    retained=SnowState(p.snow_ice,p.snow_enthalpy,
        bulk.depth*p.snow_ice/jnp.where(bulk.water>0.,bulk.water,1.))
    new_snow=set_bulk_snow(transfer.snow,retained,m)
    final=bulk_snow(new_snow)
    water=(new_soil.liquid[...,0]+new_soil.ice[...,0]-soil.liquid[...,0]-soil.ice[...,0]
        +final.water-original.water+phase.excess_water+p.meltwater)
    heat=(enthalpy(new_soil.temperature[...,0],new_soil.liquid[...,0],new_soil.ice[...,0],dry)
        -enthalpy(soil.temperature[...,0],soil.liquid[...,0],soil.ice[...,0],dry)
        +final.enthalpy-original.enthalpy+phase.excess_enthalpy)
    valid=(transfer.valid&phase.valid&jnp.isfinite(water)&(jnp.abs(water)<1e-9)
        &jnp.isfinite(heat)&(jnp.abs(heat)<1e-5))
    return SnowCollapseEquilibrium(new_snow,new_soil,m,transfer,phase,water,heat,valid)
