"""Synthetic rain/store routing and a separate cold phase/snow demonstration.

PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/hydrologic_cycle.py

Prescribed ET/heat here are illustrative boundary fluxes, not a solved land
energy budget. Every store proposal is accepted only when all flags pass.
"""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp

from soil_column import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL
from gpu_ctsm.biogeophys.aquifer import AquiferParameters
from gpu_ctsm.biogeophys.canopy_hydrology import InterceptionParameters
from gpu_ctsm.biogeophys.phase_change import supercooled_liquid
from gpu_ctsm.driver.water_cycle import WaterCycleBoundary,water_cycle_step,total_water
from gpu_ctsm.state.hydrology import WaterCycleState,CanopyWater,SurfaceWater,SnowState,AquiferState
from gpu_ctsm.state.soil import SoilState

INTERCEPTION=InterceptionParameters(.1,1.,.25,43200.,1.,1.)
AQUIFER=AquiferParameters(.45,120.,4.,.05,.001,.5,1.)
INITIAL_STORES=WaterCycleState(INITIAL,CanopyWater(0.,0.),SurfaceWater(0.,0.),SnowState(0.,0.,0.),AquiferState(500.,5.,298.))


def advance(state,boundary,*,phase_change_model=None):
    return water_cycle_step(GRID,state,HYDRAULICS,THERMAL,boundary,ROOTS,-150000.,-500.,
        1.5,.3,1800.,INTERCEPTION,AQUIFER,phase_change_model=phase_change_model)


def main():
    state=INITIAL_STORES
    step=jax.jit(advance)
    rain_total=0.;loss_total=0.;worst=0.
    for i in range(48):
        rain=.01 if i==10 else 0.
        wet=jnp.minimum(.00001,state.canopy.liquid/1800.)
        boundary=WaterCycleBoundary(rain,0.,298.,3.,wet,.000005,.00001,
            20.*jnp.sin(2.*jnp.pi*i/48.),0.,0.,298.)
        out=step(state,boundary)
        if not bool(out.valid):
            raise RuntimeError(f'routing failed at {i}: pond={out.surface.valid},soil={out.soil.valid},aquifer={out.aquifer.valid}')
        rain_total+=rain*1800.
        loss_total+=float((wet+boundary.soil_evaporation+boundary.transpiration+out.runoff+out.aquifer.baseflow)*1800.)
        worst=max(worst,abs(float(out.water_residual)))
        state=out.state
    print('48 rain/soil/pond/aquifer steps valid')
    print('max step water residual (mm):',worst)
    print('integrated water residual (mm):',float(total_water(state)-total_water(INITIAL_STORES))-rain_total+loss_total)
    # Cold column retains CH supercooled liquid, with snow accumulation above it.
    t=jnp.array([268.,276.,278.,278.]);total=INITIAL.liquid
    liquid=supercooled_liquid(t,total,HYDRAULICS.porosity,GRID.thickness,
                              HYDRAULICS.saturated_suction,HYDRAULICS.exponent)
    cold=INITIAL_STORES._replace(soil=SoilState(t,liquid,total-liquid))
    boundary=WaterCycleBoundary(0.,.001,268.,2.,0.,0.,0.,0.,-20.,0.,268.)
    frozen=jax.jit(lambda s:advance(s,boundary,phase_change_model='clapp_hornberger'))(cold)
    if not bool(frozen.valid):raise RuntimeError('cold snow/soil proposal failed')
    print('cold snow/soil phase step valid; snow water (mm):',float(frozen.state.snow.water))


if __name__=='__main__':main()
