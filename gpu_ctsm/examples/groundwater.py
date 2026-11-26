"""Synthetic FATES day/night land trajectory with a moving in-soil water table.

PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/groundwater.py

Explicit illustrative state and groundwater parameters; not the BCI replay.
"""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from canopy_energy import evaluate
from hydrologic_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL_STORES,INTERCEPTION,AQUIFER
from gpu_ctsm.driver.land import land_step,LandForcing
from gpu_ctsm.driver.groundwater import GroundwaterParameters
from gpu_ctsm.driver.soil_column import explicit_soil_state
from gpu_ctsm.driver.forcing import ForcingPolicy,prepare_arrays

PARAMETERS=GroundwaterParameters(.01,1.5,.02,500.)


def advance(state,record):
    inputs,transfer,physiology,shortwave=evaluate(return_problem=True,forcing=record,
        ground_temperature=state.soil.temperature[...,0],ground_humidity=record.specific_humidity)
    return land_step(GRID,state,HYDRAULICS,THERMAL,
        LandForcing(record.precipitation,0.,record.temperature,record.wind,jnp.sum(shortwave.ground_absorbed)),
        inputs,transfer,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
        phase_change_model=None,groundwater_parameters=PARAMETERS)


def main(days=3):
    if days<1:raise ValueError("days must be positive")
    count=48*days
    policy=ForcingPolicy('UTC',0.,'provided_declination',.5,.5,'provided',None,400.,'zero')
    time=900.+1800.*jnp.arange(count)
    solar=jnp.maximum(0.,jnp.sin(2.*jnp.pi*(time/86400.-.25)))*600.
    fields=dict(temperature=jnp.where(solar>0.,300.,295.),pressure=jnp.full(count,101325.),
        specific_humidity=jnp.full(count,.014),wind=jnp.full(count,3.),height=jnp.full(count,30.),
        shortwave=solar,precipitation=jnp.where(jnp.arange(count)==10,.01,0.))
    forcing=prepare_arrays(time,fields,0.,0.,policy,longwave=jnp.where(solar>0.,400.,360.),declination=jnp.zeros(count))
    state=INITIAL_STORES._replace(
        soil=explicit_soil_state(GRID,HYDRAULICS.porosity,298.,jnp.array([.65,.85,.98,1.])),
        aquifer=INITIAL_STORES.aquifer._replace(water_table_depth=.4))
    step=jax.jit(advance)
    worst_mass=0.;worst_energy=0.;baseflow=0.
    for i in range(count):
        out=step(state,jax.tree.map(lambda x:x[i],forcing))
        if not bool(out.valid):
            raise RuntimeError(f'step {i}: water={out.water.valid}, groundwater={out.water.aquifer.valid}, energy={out.energy_residual}, surface={out.surface_residual}')
        state=out.state
        worst_mass=max(worst_mass,abs(float(out.water.water_residual)))
        worst_energy=max(worst_energy,abs(float(out.energy_residual)))
        baseflow+=1800.*float(out.water.aquifer.baseflow)
    print(f'{count} FATES/land moving-table steps valid ({days} days)')
    print('water-table depth, initial/final (m):',.4,float(state.aquifer.water_table_depth))
    print('baseflow total (mm):',baseflow)
    print('max water residual (mm):',worst_mass)
    print('max energy residual (W/m2):',worst_energy)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--days',type=int,default=3)
    main(parser.parse_args().days)
