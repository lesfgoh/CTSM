"""Synthetic FATES with prescribed mixed soil/snow/pond cover.

PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/examples/fractional_land.py

Four half-hour steps; cover fractions are held. This is not historical replay.
"""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from canopy_energy import evaluate
from hydrologic_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL_STORES,INTERCEPTION,AQUIFER
from gpu_ctsm.driver.land import LandForcing
from gpu_ctsm.driver.fractional_land import fractional_land_step,FractionalSurfaceInputs
from gpu_ctsm.biogeophys.phase_change import enthalpy
from gpu_ctsm.state.hydrology import SnowLayers,SurfaceWater


def main():
    inputs,transfer,physiology,shortwave=evaluate(return_problem=True)
    sw=jnp.sum(shortwave.ground_absorbed)
    surfaces=FractionalSurfaceInputs(jnp.array([.4,.4,.2]),jnp.full(3,sw),jnp.array([.96,.99,.97]))
    water=jnp.array([4.,6.,0.])
    state=INITIAL_STORES._replace(
        snow=SnowLayers(water,enthalpy(jnp.array([268.,270.,273.15]),0.,water),jnp.array([.02,.03,0.])),
        surface=SurfaceWater(2.,4188.*2.),
        soil=INITIAL_STORES.soil._replace(temperature=jnp.array([278.,280.,282.,284.])))
    forcing=LandForcing(.001,0.,inputs.air_temperature,3.,sw)
    step=jax.jit(lambda state:fractional_land_step(GRID,state,HYDRAULICS,THERMAL,forcing,
        inputs,transfer,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,surfaces,
        phase_change_model=None))
    worst_water=0.;worst_heat=0.
    for i in range(4):
        out=step(state)
        if not bool(out.valid):
            raise RuntimeError(f'step {i}: energy={out.energy_residual}, roots={out.surface_residual}, water={out.water.valid}, canopy={out.canopy.valid}')
        state=out.state
        worst_water=max(worst_water,abs(float(out.water.water_residual)))
        worst_heat=max(worst_heat,abs(float(out.energy_residual)))
    print('4 FATES fractional soil/snow/pond steps valid')
    print('soil/snow/pond surface temperatures (K):',out.surface_temperature)
    print('max water residual (mm):',worst_water)
    print('max energy residual (W/m2):',worst_heat)


if __name__=='__main__':main()
