"""Synthetic FATES trajectory with source snow history and changing pond area.

PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/evolving_land.py
Prescribed radiation and synthetic parameters; not historical replay.
"""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from canopy_energy import evaluate
from hydrologic_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL_STORES,INTERCEPTION,AQUIFER
from gpu_ctsm.driver.land import LandForcing
from gpu_ctsm.driver.evolving_land import evolving_land_step,EvolvingCoverParameters
from gpu_ctsm.state.evolving_land import EvolvingLandState
from gpu_ctsm.state.snow_cover import SnowCoverState
from gpu_ctsm.biogeophys.snow_cover import SnowCoverParameters
from gpu_ctsm.biogeophys.phase_change import enthalpy
from gpu_ctsm.state.hydrology import SnowLayers,SurfaceWater


def main():
    inputs,transfer,physiology,shortwave=evaluate(return_problem=True)
    sw=jnp.full(3,jnp.sum(shortwave.ground_absorbed))
    emissivity=jnp.array([.96,.99,.97])
    parameters=EvolvingCoverParameters(.05,SnowCoverParameters(.1,2.,100.))
    water=jnp.array([4.,6.,0.])
    stores=INITIAL_STORES._replace(
        snow=SnowLayers(water,enthalpy(jnp.array([268.,270.,273.15]),0.,water),jnp.array([.02,.03,0.])),
        surface=SurfaceWater(2.,4188.*2.),
        soil=INITIAL_STORES.soil._replace(temperature=jnp.array([278.,280.,282.,284.])))
    state=EvolvingLandState(stores,SnowCoverState(.4,.4,.125,100.),0.)
    forcing=LandForcing(.001,0.,inputs.air_temperature,3.,jnp.sum(shortwave.ground_absorbed))
    step=jax.jit(lambda state:evolving_land_step(GRID,state,HYDRAULICS,THERMAL,
        forcing,inputs,transfer,physiology,ROOTS,-150000.,-500.,1800.,
        INTERCEPTION,AQUIFER,parameters,sw,emissivity,phase_change_model=None))
    maximum_water=0.;maximum_energy=0.
    for i in range(8):
        out=step(state)
        if not bool(out.valid):
            raise RuntimeError(f'step {i}: cover={out.cover_update.valid}, fractions={out.fractions.valid}, land={out.land.valid}, water={out.land.water.valid}, energy={out.energy_residual}')
        state=out.state
        maximum_water=max(maximum_water,abs(float(out.water_residual)))
        maximum_energy=max(maximum_energy,abs(float(out.energy_residual)))
    print('8 evolving-cover FATES steps valid')
    print('final soil/snow/pond fractions:',jnp.array([out.fractions.bare_flux,out.fractions.snow_flux,out.fractions.pond]))
    print('max water residual (mm):',maximum_water)
    print('max energy residual (W/m2):',maximum_energy)


if __name__=='__main__':main()
