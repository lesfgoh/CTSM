"""Apply source snow topology receipts to ordinary-soil thermal stores."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SnowLayers,SurfaceWater
from ..biogeophys.phase_change import enthalpy
from ..biogeophys.unresolved_snow import decode_saturated_unresolved_snow
from .water_cycle import total_water


class SnowThermalTransfer(NamedTuple):
    state: object  # WaterCycleState
    unresolved_snow: jax.Array
    surface_water: jax.Array  # snow melt plus soil pore excess transferred to pond, mm
    surface_enthalpy: jax.Array
    source_energy_change: jax.Array  # source low-ice receiving-temperature defect, J/m2
    water_residual: jax.Array
    energy_residual: jax.Array  # explicitly excludes the reported source numerical change
    valid: jax.Array


def apply_snow_topology(land,topology,top_dry_heat_capacity,porosity,thickness,
                        saturated_suction,exponent):
    """Apply an ordinary-soil topology proposal, without mutating old state.

    Source topology transfers retain their original parcel enthalpy. Soil
    receipts and collapsed ice equilibrate jointly with the top soil using
    the existing CH phase/pore solve; excess liquid and melt go to the pond.
    Resolved layers retain their source phase/T, grain and aerosol fields
    remain in topology.state. The land input must be the post-hydrology state
    from which topology was computed; mismatched store budgets reject it.

    This is a conservative host adapter around source topology, not a claim
    that CH inversion reproduces the Fortran's lagged phase-adjustment order.
    Caller must commit topology memory and this land state atomically.
    """
    if not isinstance(land.snow,SnowLayers):raise ValueError('source topology transfer requires SnowLayers')
    s=topology.state;r=topology.removal
    if land.snow.water.shape[-1]!=s.liquid.shape[-1]:raise ValueError('snow capacities must match')
    dry=jnp.asarray(top_dry_heat_capacity)
    soil=land.soil
    old_l=soil.liquid[...,0];old_i=soil.ice[...,0];old_t=soil.temperature[...,0]
    initial_energy=enthalpy(old_t,old_l,old_i,dry)
    needed=(r.soil_liquid+r.soil_ice>0)|r.collapsed
    supplied=initial_energy+r.soil_enthalpy+r.unresolved_enthalpy
    phase=decode_saturated_unresolved_snow(
        jnp.where(needed,old_l+old_i+r.soil_liquid+r.soil_ice,0.),
        jnp.where(needed,r.unresolved_ice,0.),jnp.where(needed,supplied,0.),
        jnp.where(needed,dry,1.),jnp.where(needed,porosity,.45),jnp.where(needed,thickness,.05),
        jnp.where(needed,saturated_suction,120.),jnp.where(needed,exponent,4.))
    p=phase.phase
    new_soil=soil._replace(temperature=soil.temperature.at[...,0].set(jnp.where(needed,p.temperature,old_t)),
        liquid=soil.liquid.at[...,0].set(jnp.where(needed,p.liquid,old_l)),
        ice=soil.ice.at[...,0].set(jnp.where(needed,p.ice,old_i)))
    snow=SnowLayers(jnp.where(s.active,s.liquid+s.ice,0.),
        jnp.where(s.active,enthalpy(s.temperature,s.liquid,s.ice),0.),jnp.where(s.active,s.depth,0.))
    snow=snow._replace(water=snow.water.at[...,0].set(jnp.where(r.collapsed,p.snow_ice,snow.water[...,0])),
        enthalpy=snow.enthalpy.at[...,0].set(jnp.where(r.collapsed,p.snow_enthalpy,snow.enthalpy[...,0])),
        depth=snow.depth.at[...,0].set(jnp.where(r.collapsed,r.unresolved_depth*p.snow_ice/
            jnp.where(r.unresolved_ice>0,r.unresolved_ice,1.),snow.depth[...,0])))
    surface_water=jnp.where(needed,phase.excess_water+p.meltwater,0.)
    surface_heat=jnp.where(needed,phase.excess_enthalpy,0.)
    surface=SurfaceWater(land.surface.water+surface_water,land.surface.enthalpy+surface_heat)
    final=land._replace(soil=new_soil,snow=snow,surface=surface)
    water=total_water(final)-total_water(land)+r.discarded_water
    energy=(enthalpy(new_soil.temperature[...,0],new_soil.liquid[...,0],new_soil.ice[...,0],dry)-initial_energy+
        jnp.sum(final.snow.enthalpy-land.snow.enthalpy,axis=-1)+surface_heat+
        r.discarded_enthalpy-r.internal_energy_change)
    valid=topology.valid&phase.valid&jnp.isfinite(dry)&(dry>0)&jnp.isfinite(water)&(jnp.abs(water)<1e-8)&\
        jnp.isfinite(energy)&(jnp.abs(energy)<1e-5)&jnp.isfinite(surface.water)&(surface.water>=0)&\
        jnp.isfinite(surface.enthalpy)&jnp.isfinite(surface_water)&(surface_water>=0)
    return SnowThermalTransfer(final,r.collapsed&(p.snow_ice>0),surface_water,surface_heat,
        r.internal_energy_change,water,energy,valid)
