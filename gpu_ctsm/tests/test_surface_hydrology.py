import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest

from gpu_ctsm.biogeophys.canopy_hydrology import InterceptionParameters,intercept_precipitation
from gpu_ctsm.biogeophys.surface_water import infiltration_capacity,route_surface_water
from gpu_ctsm.biogeophys.aquifer import AquiferParameters,aquifer_step
from gpu_ctsm.biogeophys.snow import new_snow_density
from gpu_ctsm.state.hydrology import CanopyWater,SurfaceWater,AquiferState

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/hydrology_reference.json').read_text())
INTERCEPTION=InterceptionParameters(.1,1.,.25,43200.,1.,1.)
AQUIFER=AquiferParameters(.45,120.,4.,.05,.001,.5,1.)


@pytest.mark.parametrize('index,model,rain,snow,temp,wind,liquid,solid',[
    (0,'clm5',.01,0.,285.,3.,0.,0.),(1,'clm4',.001,.002,268.,3.,.1,.2),
    (2,'clm5',0.,0.,275.,5.,1.,1.)])
def test_compiled_interception_excess_unload_wet(index,model,rain,snow,temp,wind,liquid,solid):
    out=jax.jit(lambda:intercept_precipitation(CanopyWater(liquid,solid),rain,snow,temp,wind,1.5,.3,1800.,INTERCEPTION,model=model))()
    assert out.valid
    values=jnp.array([out.state.liquid,out.state.snow,out.rain_throughfall,out.snow_throughfall,
        out.intercepted_rain,out.intercepted_snow,out.liquid_drip,out.snow_unloading,
        out.wet_fraction,out.dry_fraction,out.snow_cover_fraction,out.water_residual])
    np.testing.assert_allclose(values,REFERENCE['interception'][index],rtol=1e-12,atol=1e-13)


def test_compiled_infiltration_and_fresh_density():
    capacity,valid=infiltration_capacity(jnp.array([.002,.001,.003]),jnp.array([.1,.3,.05]),0.,6.)
    assert valid
    np.testing.assert_allclose(capacity,REFERENCE['infiltration'],rtol=1e-13)
    temps=jnp.array([280.,270.,250.,210.])
    rho=jnp.concatenate([new_snow_density(temps,cold_model=model) for model in ('anderson1976','slater2017')])
    np.testing.assert_allclose(rho,REFERENCE['fresh_density'],rtol=1e-13)
    with pytest.raises(ValueError,match='three'):
        infiltration_capacity(jnp.ones(2),jnp.zeros(2),0.,6.)


def test_surface_infiltration_storage_runoff_and_heat():
    state=SurfaceWater(1.,4188.*1.*10.)
    out=jax.jit(route_surface_water)(state,.01,285.,.002,1800.,2.)
    assert out.valid
    np.testing.assert_allclose(out.infiltration,.002)
    np.testing.assert_allclose(out.state.water,2.)
    np.testing.assert_allclose(out.runoff,(19.-3.6-2.)/1800.)
    assert abs(out.water_residual)<1e-10
    assert abs(out.energy_residual)<1e-6
    grad=jax.grad(lambda rain:route_surface_water(state,rain,285.,.002,1800.,2.).runoff)(.01)
    np.testing.assert_allclose(grad,1.)
    invalid=route_surface_water(SurfaceWater(0.,0.),0.,280.,.001,1800.,2.,evaporation=.01)
    assert not invalid.valid
    dry=route_surface_water(SurfaceWater(0.,0.),0.,280.,.001,1800.,2.)
    assert dry.valid
    dew=route_surface_water(SurfaceWater(0.,0.),0.,280.,0.,1800.,2.,evaporation=-.0001)
    assert dew.valid
    np.testing.assert_allclose(dew.state.water,.18)


def test_compiled_deep_aquifer_and_supply_limits():
    state=AquiferState(500.,5.,298.)
    out=jax.jit(aquifer_step)(state,.0001,298.,1800.,AQUIFER)
    assert out.valid
    np.testing.assert_allclose([out.state.water,out.state.water_table_depth,out.baseflow],REFERENCE['aquifer'],rtol=1e-13)
    assert abs(out.water_residual)<1e-10
    assert abs(out.energy_residual)<1e-6
    grad=jax.grad(lambda recharge:aquifer_step(state,recharge,298.,1800.,AQUIFER).state.water)(.0001)
    eps=1e-7
    fd=(aquifer_step(state,.0001+eps,298.,1800.,AQUIFER).state.water-aquifer_step(state,.0001-eps,298.,1800.,AQUIFER).state.water)/(2*eps)
    np.testing.assert_allclose(grad,fd,rtol=1e-7)
    assert not aquifer_step(state,-1.,298.,1800.,AQUIFER).valid
    assert not aquifer_step(state._replace(water_table_depth=1.0001),.01,298.,1800.,AQUIFER).valid
    bounded=aquifer_step(AquiferState(.001,5.,298.),0.,298.,1800.,AQUIFER)
    assert bounded.valid
    np.testing.assert_allclose(bounded.state.water,0.,atol=1e-15)
    assert bounded.limited_baseflow>0.


def test_saturated_runoff_bypasses_cool_pond_with_incoming_enthalpy():
    state = SurfaceWater(1., 4188. * 5.)
    out = route_surface_water(state, .01, 293.15, .003, 100., 0.,
                              saturated_runoff_fraction=.4)
    assert out.valid
    np.testing.assert_allclose(out.infiltration, .003)
    bypass = .004
    pond_runoff = (1. + 100. * .006) / 100. - .003
    np.testing.assert_allclose(out.runoff, bypass + pond_runoff)
    np.testing.assert_allclose(out.runoff_enthalpy,
        4188. * (bypass * 20. + pond_runoff * (out.water_temperature - 273.15)))
    assert abs(out.water_residual) < 1e-10
    assert abs(out.energy_residual) < 1e-6
    legacy = route_surface_water(state, .01, 293.15, .003, 100., 0.)
    zero = route_surface_water(state, .01, 293.15, .003, 100., 0.,
                               saturated_runoff_fraction=0.)
    jax.tree.map(np.testing.assert_array_equal, legacy, zero)
