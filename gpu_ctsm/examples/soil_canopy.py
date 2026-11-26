"""Synthetic day/night canopy–soil sequence, no rain/snow/ponding/aquifer.

PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/soil_canopy.py

All soil/vegetation/weather values are illustrative. This is a sequential
flux-coupling demonstration, not a complete land timestep or BCI replay.
"""
import jax
import jax.numpy as jnp

from canopy_energy import evaluate
from soil_column import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL
from gpu_ctsm.biogeophys.aerodynamics import litter_resistance
from gpu_ctsm.biogeophys.soil_hydraulics import root_uptake
from gpu_ctsm.biogeophys.soil_water import matric_suction
from gpu_ctsm.biogeophys.soil_surface import ground_exchange
from gpu_ctsm.driver.forcing import ForcingPolicy,prepare_arrays
from gpu_ctsm.driver.soil_column import SoilBoundary,soil_column_step,soil_surface_conditions
from gpu_ctsm.radiation import NormanInputs,apply_shortwave,norman_radiation


def one_step(state,canopy_liquid,record):
    surface=soil_surface_conditions(GRID,state,HYDRAULICS,record.pressure,record.specific_humidity)
    stress=root_uptake(matric_suction(state.liquid,GRID,HYDRAULICS),state.temperature,
        state.liquid/(1000.*GRID.thickness),HYDRAULICS.porosity,ROOTS,0.,-150000.,-500.)
    canopy=evaluate(surface_layer=True,forcing=record,ground_temperature=surface.temperature,
        ground_humidity=surface.specific_humidity,liquid_water=canopy_liquid,
        initial_temperature=surface.temperature,soil_stress=stress.stress)
    geometry=NormanInputs(jnp.array([[[.5,.6,.4]]]),jnp.array([[[.1,.1,.1]]]),jnp.ones((1,1,3)),
        jnp.array([[3]]),jnp.array([[.1,.4]]),jnp.array([[.15,.3]]),jnp.array([[.05,.3]]),
        jnp.array([[.01,.2]]),jnp.array([.1]),jnp.array([.8]),jnp.array([.12,.24]),jnp.array([.1,.2]),0.,record.coszen)
    shortwave=apply_shortwave(geometry,norman_radiation(geometry),record.direct_shortwave,record.diffuse_shortwave)
    litter=litter_resistance(canopy.transfer.leaf_air_speed,0.,.2,.05)
    ground=ground_exchange(surface.temperature,surface.specific_humidity,canopy.energy.temperature,
        canopy.canopy_air_temperature,canopy.energy.canopy_humidity,canopy.transfer,
        jnp.sum(shortwave.ground_absorbed),record.longwave,record.density,.85,.96,
        litter_resistance=litter,soil_beta=.6)
    boundary=SoilBoundary(0.,ground.evaporation,canopy.energy.exchange.transpiration,ground.soil_heat,0.,
                          record.temperature,state.temperature[-1])
    soil=soil_column_step(GRID,state,HYDRAULICS,THERMAL,boundary,ROOTS,-150000.,-500.,1800.)
    residual=(jnp.sum(soil.state.liquid-state.liquid)+canopy.energy.water.liquid-canopy_liquid
        +1800.*(ground.evaporation+canopy.energy.exchange.evaporation+soil.water.interface_flux[-1]))
    valid=soil.valid&canopy.valid&surface.valid&ground.valid&shortwave.valid&stress.valid
    return soil,canopy,residual,valid


if __name__=='__main__':
    policy=ForcingPolicy('UTC',0.,'provided_declination',.5,.5,'provided',None,400.,'zero')
    time=900.+1800.*jnp.arange(48)
    phase=2.*jnp.pi*(time/86400.-.25)
    solar=jnp.maximum(0.,jnp.sin(phase))*600.
    day=solar>0.
    fields=dict(temperature=jnp.where(day,300.,295.),pressure=jnp.full(48,101325.),
        specific_humidity=jnp.full(48,.014),wind=jnp.full(48,3.),height=jnp.full(48,30.),
        shortwave=solar,precipitation=jnp.zeros(48))
    forcing=prepare_arrays(time,fields,0.,0.,policy,longwave=jnp.where(day,400.,360.),declination=jnp.zeros(48))
    step=jax.jit(one_step)
    state=INITIAL;canopy_water=jnp.array(.02);worst=0.
    for i in range(48):
        record=jax.tree_util.tree_map(lambda x:x[i],forcing)
        soil,canopy,budget,valid=step(state,canopy_water,record)
        if not bool(valid):raise RuntimeError(f'Coupled proposal failed at step {i}: canopy={canopy.valid}, soil={soil.valid}')
        state,canopy_water=soil.state,canopy.energy.water.liquid
        worst=max(worst,abs(float(budget)))
    print('48 canopy–soil half-hour steps valid; no rain or ice')
    print('max combined soil+canopy water residual (mm):',worst)
    print('final soil temperatures (K):',state.temperature)
