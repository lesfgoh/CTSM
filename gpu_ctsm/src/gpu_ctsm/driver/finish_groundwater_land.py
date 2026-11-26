"""Complete deferred source drainage after external snow topology."""
import jax.numpy as jnp
from ..state.soil import SoilState
from ..biogeophys.soil_domain import layer_count,hydrologic_grid,hydrologic_parameters
from ..biogeophys.soil_thermal import thermal_properties
from ..biogeophys.groundwater import perched_water_table
from ..biogeophys.perched_drainage import perched_drainage
from ..biogeophys.surface_water import route_surface_water
from .groundwater import groundwater_drainage
from .water_cycle import total_water
from .land import land_enthalpy


def finish_groundwater_land(grid,initial,physical,hydraulics,thermal,timestep,parameters,*,
        phase_change_model=None,maximum_ponding=2.,hydrologic_layers=None,bedrock=None,
        perched_parameters=None):
    """Finish a topology-complete, recharge-only physical proposal once.

    Physical is a land output with deferred groundwater drainage. Topology
    has already amended its independent receipts. The thermal root is not
    rerun after drainage, matching the source hold order. This selected
    boundary routes liquid excess without a new snow-freezing transition.
    """
    water=physical.water
    if water.aquifer.drainage is not None or water.drainage_surface is not None:
        raise ValueError('source drainage must be deferred and completed exactly once')
    pre=physical.state
    h=layer_count(grid,hydrologic_layers);hg=hydrologic_grid(grid,h)
    hp=hydrologic_parameters(hydraulics,grid,h)
    domain=dict(hydrologic_layers=h,bedrock=bedrock)
    props=thermal_properties(grid,*pre.soil,hp.porosity,thermal,**domain)
    dry=props.heat_capacity[...,:h]-4188.*pre.soil.liquid[...,:h]-2117.27*pre.soil.ice[...,:h]
    prepared=water.aquifer.pre_drainage._replace(soil=SoilState(*(x[...,:h] for x in pre.soil)))
    aquifer=groundwater_drainage(hg,prepared,hp,dry,timestep,parameters,phase_model=phase_change_model)
    soil=SoilState(*(original.at[...,:h].set(updated) for original,updated in zip(pre.soil,aquifer.soil)))
    lateral=jnp.zeros_like(aquifer.baseflow);lateral_heat=lateral;perched=None;perched_valid=True
    if perched_parameters is not None:
        hs=SoilState(*(x[...,:h] for x in soil))
        table=perched_water_table(hg,hs,hp.porosity,aquifer.state.water_table_depth)
        perched=perched_drainage(hg,hs,hp,table.frost_depth,table.perched_depth,*perched_parameters,timestep)
        soil=soil._replace(liquid=soil.liquid.at[...,:h].set(perched.state.liquid))
        lateral=perched.drainage;lateral_heat=perched.enthalpy_flux
        perched_valid=table.valid&perched.valid
    mass=aquifer.surface_water
    temperature=273.15+aquifer.surface_enthalpy/(4188.*jnp.where(mass>0.,mass,1.))
    routed=route_surface_water(pre.surface,mass/timestep,temperature,0.,timestep,maximum_ponding)
    final=pre._replace(soil=soil,aquifer=aquifer.state,surface=routed.state)
    export=aquifer.baseflow+lateral+routed.runoff
    export_heat=aquifer.enthalpy_flux+lateral_heat+4188.*routed.runoff*(routed.water_temperature-273.15)
    residual=water.water_residual+total_water(final)-total_water(pre)+export*timestep
    energy_output=physical.energy_output+export_heat
    energy=(land_enthalpy(grid,final,hp.porosity,thermal,**domain)
        -land_enthalpy(grid,initial,hp.porosity,thermal,**domain))/timestep-physical.energy_input+energy_output
    valid=(physical.valid&aquifer.valid&props.valid&perched_valid&routed.valid
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-8)&jnp.isfinite(energy)&(jnp.abs(energy)<1e-4))
    water=water._replace(state=final,aquifer=aquifer,perched=perched,
        runoff=water.runoff+lateral+routed.runoff,pre_drainage=pre,drainage_surface=routed,
        water_residual=residual,valid=valid)
    return physical._replace(state=final,water=water,energy_output=energy_output,energy_residual=energy,valid=valid)
