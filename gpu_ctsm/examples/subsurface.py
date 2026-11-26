"""FATES land over four water layers and two deeper dry thermal/rock layers.

PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/subsurface.py

Synthetic weather/parameters, explicit impermeable hydrologic bottom and
source modified-potential option; this is not the archived BCI configuration.
"""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from canopy_energy import evaluate
from hydrologic_cycle import INTERCEPTION,AQUIFER,INITIAL_STORES
from soil_column import HYDRAULICS,THERMAL
from gpu_ctsm.biogeophys.soil_grid import grid_from_interfaces
from gpu_ctsm.biogeophys.soil_domain import BedrockParameters,hydrologic_grid
from gpu_ctsm.biogeophys.soil_hydraulics import root_profile
from gpu_ctsm.biogeophys.groundwater import water_table_equilibrium,perched_water_table
from gpu_ctsm.driver.soil_column import explicit_soil_state
from gpu_ctsm.driver.land import LandForcing,land_step
from gpu_ctsm.driver.forcing import ForcingPolicy,prepare_arrays
from gpu_ctsm.state.soil import SoilState

GRID=grid_from_interfaces([0.,.05,.2,.5,1.,2.,4.]);H=4
HG=hydrologic_grid(GRID,H)
ROOTS=root_profile(HG.interfaces,7.,1.)
SOIL=explicit_soil_state(GRID,HYDRAULICS.porosity,jnp.array([300.,299.,298.,298.,290.,285.]),.65,hydrologic_layers=H)
INITIAL=INITIAL_STORES._replace(soil=SOIL)


def advance(state,record):
    inputs,transfer,physiology,shortwave=evaluate(return_problem=True,forcing=record,
        ground_temperature=state.soil.temperature[...,0],ground_humidity=record.specific_humidity)
    return land_step(GRID,state,HYDRAULICS,THERMAL,
        LandForcing(record.precipitation,0.,record.temperature,record.wind,jnp.sum(shortwave.ground_absorbed)),
        inputs,transfer,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
        phase_change_model=None,hydrologic_layers=H,bedrock=BedrockParameters(),equilibrium_flow=True)


def main():
    policy=ForcingPolicy('UTC',0.,'provided_declination',.5,.5,'provided',None,400.,'zero')
    time=900.+1800.*jnp.arange(48)
    solar=jnp.maximum(0.,jnp.sin(2.*jnp.pi*(time/86400.-.25)))*600.
    fields=dict(temperature=jnp.where(solar>0.,300.,295.),pressure=jnp.full(48,101325.),
        specific_humidity=jnp.full(48,.014),wind=jnp.full(48,3.),height=jnp.full(48,30.),
        shortwave=solar,precipitation=jnp.where(jnp.arange(48)==10,.01,0.))
    records=prepare_arrays(time,fields,0.,0.,policy,longwave=jnp.where(solar>0.,400.,360.),declination=jnp.zeros(48))
    state=INITIAL;step=jax.jit(advance);max_water=0.;max_energy=0.
    for i in range(48):
        out=step(state,jax.tree.map(lambda x:x[i],records))
        if not bool(out.valid):raise RuntimeError(f'step {i} failed: energy={out.energy_residual}, surface={out.surface_residual}, water={out.water.valid}')
        state=out.state
        max_water=max(max_water,abs(float(out.water.water_residual)))
        max_energy=max(max_energy,abs(float(out.energy_residual)))
    print('48 FATES/land steps valid: four water layers, six thermal layers')
    print('max water residual (mm):',max_water)
    print('max energy residual (W/m2):',max_energy)
    print('rock liquid/ice (mm):',state.soil.liquid[H:]+state.soil.ice[H:])
    print('rock temperature change (K):',state.soil.temperature[H:]-SOIL.temperature[H:])
    profile=water_table_equilibrium(HG,HYDRAULICS,state.aquifer.water_table_depth)
    print('source equilibrium layer-mean volumetric water:',profile.volume)
    temps=jnp.array([280.,280.,268.,268.]);sat=jnp.array([.3,.88,1.,1.])
    perched=perched_water_table(HG,SoilState(temps,jnp.where(temps>273.15,sat*.45*HG.thickness*1000.,0.),
        jnp.where(temps<=273.15,sat*.45*HG.thickness*917.,0.)),HYDRAULICS.porosity,3.)
    if not bool(perched.valid):raise RuntimeError('perched diagnostic failed')
    print('separate source perched/frost depths (m):',perched.perched_depth,perched.frost_depth)


if __name__=='__main__':main()
