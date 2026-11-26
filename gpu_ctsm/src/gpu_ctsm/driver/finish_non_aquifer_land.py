"""Finish non-aquifer drainage after external source-snow transfers."""
import jax.numpy as jnp
from ..state.soil import SoilState
from ..biogeophys.soil_domain import layer_count,hydrologic_grid,hydrologic_parameters
from .non_aquifer_drainage import non_aquifer_drainage_step,NonAquiferWaterOutput
from .land import land_enthalpy


def finish_non_aquifer_land(grid,initial,physical,hydraulics,thermal,timestep,parameters,perched_parameters,*,
        hydrologic_layers=None,bedrock=None):
    """Complete once; source diagnosis predates topology, withdrawals follow it."""
    water=physical.water
    if water.non_aquifer_prepared is None or water.aquifer.drainage is not None:
        raise ValueError('non-aquifer drainage must be deferred and completed exactly once')
    h=layer_count(grid,hydrologic_layers);hg=hydrologic_grid(grid,h)
    hp=hydrologic_parameters(hydraulics,grid,h);pre=physical.state
    stage=pre._replace(soil=SoilState(*(x[...,:h] for x in pre.soil)))
    result=non_aquifer_drainage_step(hg,stage,hp,water.non_aquifer_prepared,parameters,perched_parameters,timestep)
    final=result.state._replace(soil=SoilState(*(old.at[...,:h].set(new) for old,new in zip(pre.soil,result.state.soil))))
    before=pre._replace(aquifer=result.pre_drainage.aquifer)
    energy_input=physical.energy_input+result.source_energy_change/timestep
    energy_output=physical.energy_output+result.energy_export/timestep
    energy=(land_enthalpy(grid,final,hp.porosity,thermal,hydrologic_layers=h,bedrock=bedrock)
        -land_enthalpy(grid,initial,hp.porosity,thermal,hydrologic_layers=h,bedrock=bedrock))/timestep-energy_input+energy_output
    residual=water.water_residual+result.water_residual
    valid=(physical.valid&result.valid&(parameters.bedrock_index==h)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-8)&jnp.isfinite(energy)&(jnp.abs(energy)<1e-4))
    aquifer=NonAquiferWaterOutput(final.aquifer,result.lateral.drainage,
        result.lateral.drainage_enthalpy_flux+result.lateral.ice_enthalpy_flux,result.valid,result.lateral)
    updated=water._replace(state=final,aquifer=aquifer,perched=result.perched,
        non_aquifer=result,pre_drainage=before,runoff=water.runoff+result.perched.drainage,
        ice_runoff=result.lateral.ice_runoff,source_energy_change=result.source_energy_change,
        water_residual=residual,valid=valid)
    return physical._replace(state=final,water=updated,energy_input=energy_input,
        energy_output=energy_output,energy_residual=energy,valid=valid)
