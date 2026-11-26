"""Synthetic unfrozen column: heat/water budgets and a hydraulic gradient.

PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/soil_column.py
"""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp

from gpu_ctsm.biogeophys.soil_grid import grid_from_interfaces
from gpu_ctsm.biogeophys.soil_hydraulics import SoilHydraulics,root_profile
from gpu_ctsm.biogeophys.soil_thermal import SoilThermalParameters
from gpu_ctsm.driver.soil_column import explicit_soil_state,SoilBoundary,soil_column_step

GRID=grid_from_interfaces([0.,.05,.2,.5,1.])
HYDRAULICS=SoilHydraulics(jnp.full(4,.45),jnp.full(4,.002),jnp.full(4,120.),jnp.full(4,4.))
THERMAL=SoilThermalParameters(2e6,2.,.25)
ROOTS=root_profile(GRID.interfaces,7.,1.)
INITIAL=explicit_soil_state(GRID,HYDRAULICS.porosity,jnp.array([300.,299.,298.,298.]),.65)


def advance(state,solar_phase,conductivity=.002):
    boundary=SoilBoundary(.0001,.00001,.00002,30.*jnp.sin(solar_phase),0.,298.,298.)
    return soil_column_step(GRID,state,HYDRAULICS._replace(saturated_conductivity=jnp.full(4,conductivity)),
                            THERMAL,boundary,ROOTS,-150000.,-500.,1800.)


if __name__=='__main__':
    def scan_step(state,phase):
        out=advance(state,phase)
        return out.state,out
    _,series=jax.jit(lambda state:jax.lax.scan(scan_step,state,jnp.arange(48)*2.*jnp.pi/48.))(INITIAL)
    if not bool(jnp.all(series.valid)):raise RuntimeError('Soil column proposal failed')
    gradient=jax.jit(jax.grad(lambda k:advance(INITIAL,jnp.pi/2.,k).state.liquid[0]))(.002)
    print('48 half-hour soil steps valid')
    print('max water residual (mm):',float(jnp.max(jnp.abs(series.water.water_residual))))
    print('max energy residual (W/m2):',float(jnp.max(jnp.abs(series.energy_residual))))
    print('d(top layer water)/d(Ksat):',float(gradient))
