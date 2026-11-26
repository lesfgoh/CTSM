"""Synthetic FATES physiology/radiation + solved land heat/water stores.

PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/land.py

Illustrative parameters and forcing; no claim of historical replay. Transfer
is fixed in this example; tests additionally exercise atmospheric stability.
"""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from canopy_energy import evaluate
from hydrologic_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL_STORES,INTERCEPTION,AQUIFER
from gpu_ctsm.driver.land import land_step,LandForcing
from gpu_ctsm.driver.forcing import ForcingPolicy,prepare_arrays
from gpu_ctsm.biogeophys.phase_change import enthalpy,supercooled_liquid
from gpu_ctsm.biogeophys.snow_layers import SnowCompactionParameters
from gpu_ctsm.state.hydrology import SnowLayers
from gpu_ctsm.state.soil import SoilState


def step(state,record,*,frozen=False):
    inputs,transfer,physiology,shortwave=evaluate(return_problem=True,forcing=record,
        ground_temperature=state.soil.temperature[...,0],ground_humidity=record.specific_humidity)
    # Explicit phase policy for these two synthetic cases: warm rain/cold snow.
    rain=0. if frozen else record.precipitation
    snow=record.precipitation if frozen else 0.
    forcing=LandForcing(rain,snow,record.temperature,record.wind,jnp.sum(shortwave.ground_absorbed))
    return land_step(GRID,state,HYDRAULICS,THERMAL,forcing,inputs,transfer,physiology,ROOTS,
        -150000.,-500.,1800.,INTERCEPTION,AQUIFER,initial_canopy_temperature=record.temperature,
        phase_change_model='clapp_hornberger' if frozen else None,
        snow_compaction=SnowCompactionParameters(9e5,100.))


def main():
    policy=ForcingPolicy('UTC',0.,'provided_declination',.5,.5,'provided',None,400.,'zero')
    time=900.+1800.*jnp.arange(48)
    solar=jnp.maximum(0.,jnp.sin(2.*jnp.pi*(time/86400.-.25)))*600.
    fields=dict(temperature=jnp.where(solar>0.,300.,295.),pressure=jnp.full(48,101325.),
        specific_humidity=jnp.full(48,.014),wind=jnp.full(48,3.),height=jnp.full(48,30.),
        shortwave=solar,precipitation=jnp.where(jnp.arange(48)==10,.01,0.))
    forcing=prepare_arrays(time,fields,0.,0.,policy,longwave=jnp.where(solar>0.,400.,360.),declination=jnp.zeros(48))
    run=jax.jit(step)
    state=INITIAL_STORES;worst_mass=0.;worst_energy=0.
    for i in range(48):
        record=jax.tree.map(lambda x:x[i],forcing)
        out=run(state,record)
        if not bool(out.valid):
            raise RuntimeError(f'land step {i} failed: surface={out.surface_residual}, energy={out.energy_residual}, water={out.water.valid}, canopy={out.canopy.valid}')
        state=out.state
        worst_mass=max(worst_mass,abs(float(out.water.water_residual)))
        worst_energy=max(worst_energy,abs(float(out.energy_residual)))
    print('48 FATES canopy/ground/pond/soil/aquifer steps valid')
    print('max whole-land mass residual (mm):',worst_mass)
    print('max whole-land energy residual (W/m2):',worst_energy)
    cold_record=jax.tree.map(lambda x:x[0],forcing)._replace(temperature=jnp.array(268.),
        specific_humidity=jnp.array(.001),precipitation=jnp.array(.001),
        longwave=jnp.array(240.),potential_temperature=jnp.array(268.),
        density=jnp.array(101325./(287.04*268.*(1.+.61*.001))))
    t=jnp.array([268.,276.,278.,278.]);water=INITIAL_STORES.soil.liquid
    liquid=supercooled_liquid(t,water,HYDRAULICS.porosity,GRID.thickness,120.,4.)
    snow_water=jnp.array([5.,10.,15.,0.])
    cold=INITIAL_STORES._replace(soil=SoilState(t,liquid,water-liquid),
        snow=SnowLayers(snow_water,enthalpy(jnp.array([268.,270.,272.,273.15]),0.,snow_water),jnp.array([.05,.1,.15,0.])))
    out=jax.jit(lambda s:step(s,cold_record,frozen=True))(cold)
    if not bool(out.valid):raise RuntimeError(f'cold land step failed: energy={out.energy_residual}, surface={out.surface_residual}, water={out.water.valid}')
    print('cold multilayer snow/FATES/frozen soil valid; energy residual (W/m2):',float(out.energy_residual))


if __name__=='__main__':main()
