"""Whole-land mass/enthalpy and implicit surface/canopy derivatives."""
from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.canopy_energy import CanopyEnergyInputs
from gpu_ctsm.biogeophys.aerodynamics import CanopyTransfer,AerodynamicParameters
from gpu_ctsm.biogeophys.surface_layer import roughness_zeng_wang
from gpu_ctsm.biogeophys.phase_change import supercooled_liquid
from gpu_ctsm.biogeophys.snow_layers import SnowCompactionParameters
from gpu_ctsm.driver.land import land_step,LandForcing,land_enthalpy
from gpu_ctsm.driver.surface_canopy import solve_surface_canopy
from gpu_ctsm.state.hydrology import SnowLayers,SurfaceWater
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL,INTERCEPTION,AQUIFER

class Patch(NamedTuple):
    stomatal_resistance: jax.Array
class Physiology(NamedTuple):
    patch: Patch
    converged: jax.Array


def physiology(t,q,rb,stress):
    return Physiology(Patch(200./jnp.maximum(stress,.01)),jnp.isfinite(t)&jnp.isfinite(q)&jnp.isfinite(rb))

TRANSFER=CanopyTransfer(30.,40.,40.,100.,100.,.3,True)
INPUT=CanopyEnergyInputs(298.,.012,298.,.018,101325.,1.18,250.,400.,.85,.96,1.5,.3,0.,.8,0.,0.,1800.,20.,.6,100.)
FORCING=LandForcing(.001,0.,298.,3.,70.)


def advance(state=INITIAL,x=INPUT,forcing=FORCING,*,phase=None,solver=None):
    return land_step(GRID,state,HYDRAULICS,THERMAL,forcing,x,TRANSFER,physiology,ROOTS,-150000.,-500.,
        1800.,INTERCEPTION,AQUIFER,phase_change_model=phase,canopy_solver=solver)


def test_joint_rain_canopy_soil_groundwater_and_pond_energy():
    out=jax.jit(advance)()
    assert out.valid
    assert abs(out.surface_residual)<1e-6
    assert abs(out.energy_residual)<1e-4
    assert abs(out.water.water_residual)<1e-8
    # Interception and wet-store loss occur exactly once.
    np.testing.assert_allclose(out.state.canopy.liquid,out.canopy.energy.water.liquid,atol=1e-12)
    np.testing.assert_allclose((land_enthalpy(GRID,out.state,HYDRAULICS.porosity,THERMAL)
        -land_enthalpy(GRID,INITIAL,HYDRAULICS.porosity,THERMAL))/1800.,out.energy_input-out.energy_output,atol=1e-4)
    pond=INITIAL._replace(surface=SurfaceWater(2.,2.*4188.*20.))
    pond_out=jax.jit(advance)(pond)
    assert pond_out.valid and pond_out.ground.evaporation>0.
    assert abs(pond_out.energy_residual)<1e-4
    # Capillary input must fail if the aquifer cannot fund it.
    dry=INITIAL._replace(soil=INITIAL.soil._replace(liquid=INITIAL.soil.liquid*.3),
        aquifer=INITIAL.aquifer._replace(water=0.,water_table_depth=1.1))
    failed=jax.jit(advance)(dry,forcing=FORCING._replace(rain=0.))
    assert not failed.valid
    assert failed.water.soil.water.interface_flux[-1]<0.
    funded=dry._replace(aquifer=dry.aquifer._replace(water=500.))
    capillary=jax.jit(advance)(funded,forcing=FORCING._replace(rain=0.))
    assert capillary.valid and capillary.water.soil.water.interface_flux[-1]<0.
    assert abs(capillary.energy_residual)<1e-4


def test_snow_frozen_soil_energy_with_sublimation_and_intercepted_snow():
    t=jnp.array([268.,276.,278.,278.]);total=INITIAL.soil.liquid
    liquid=supercooled_liquid(t,total,HYDRAULICS.porosity,GRID.thickness,120.,4.)
    state=INITIAL._replace(soil=INITIAL.soil._replace(temperature=t,liquid=liquid,ice=total-liquid),
        snow=SnowLayers(jnp.zeros(4),jnp.zeros(4),jnp.zeros(4)))
    x=INPUT._replace(air_temperature=268.,air_humidity=.001,incoming_longwave=240.,absorbed_shortwave=0.)
    forcing=LandForcing(0.,.001,268.,3.,0.)
    out=jax.jit(lambda s:advance(s,x,forcing,phase='clapp_hornberger'))(state)
    assert out.valid
    assert out.ground.evaporation>0. and out.state.canopy.snow>0.
    assert abs(out.energy_residual)<1e-4 and abs(out.water.water_residual)<1e-8
    assert out.surface_temperature<273.15


def test_short_land_trajectory_gradient_and_batch():
    def trajectory(solar):
        def step(state,i):
            out=advance(state,x=INPUT._replace(absorbed_shortwave=solar),forcing=FORCING._replace(rain=jnp.where(i==0,.001,0.)))
            return out.state,(out.valid,out.energy_residual)
        final,(valid,residual)=jax.lax.scan(step,INITIAL,jnp.arange(2))
        return final.soil.temperature[0],jnp.all(valid),residual
    f=jax.jit(trajectory)
    assert f(250.)[1]
    grad=jax.jit(jax.grad(lambda solar:trajectory(solar)[0]))(250.)
    eps=.1;fd=(f(250.+eps)[0]-f(250.-eps)[0])/(2*eps)
    assert abs(grad)>0.
    np.testing.assert_allclose(grad,fd,rtol=1e-4,atol=1e-8)
    out=jax.jit(jax.vmap(lambda solar:advance(x=INPUT._replace(absorbed_shortwave=solar))))(jnp.array([200.,250.]))
    assert np.all(out.valid)
    np.testing.assert_allclose(out.energy_residual,0.,atol=1e-4)


def test_land_with_atmospheric_stability_solver():
    geometry=roughness_zeng_wang(1.5,.3,13.,2.,.01,30.,30.,30.,height_reference='host_offset')
    def solver(inputs,leaf,t):
        return solve_surface_canopy(inputs,geometry,3.,298.,.04,20.,.01,
            AerodynamicParameters(.01,13.,.45,.004),leaf,t,warm_start=True)
    out=jax.jit(lambda:advance(solver=solver))()
    assert out.valid
    assert abs(out.energy_residual)<1e-4
    np.testing.assert_allclose(out.canopy.stability_residual,0.,atol=1e-6)
