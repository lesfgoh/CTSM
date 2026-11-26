import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.pond_freezing import source_pond_freezing,add_surface_ice
from gpu_ctsm.biogeophys.surface_water import route_surface_water
from gpu_ctsm.biogeophys.phase_change import decode_enthalpy,supercooled_liquid
from gpu_ctsm.state.hydrology import SurfaceWater,SnowState,SnowLayers
from gpu_ctsm.state.soil import SoilState
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/pond_freezing_reference.json').read_text())

@pytest.mark.parametrize('i,t,f,d',[(0,270.,1.,0.),(1,180.,1.,0.),(2,280.,1.,0.),(3,270.,.3,-20.),(4,270.,0.,0.)])
def test_compiled_pond_adjustment(i,t,f,d):
    out=jax.jit(source_pond_freezing)(2.,t,f,8376.,d,1800.)
    assert out.valid
    np.testing.assert_allclose(out[:4],REFERENCE['cases'][i],rtol=1e-13,atol=1e-12)


@pytest.mark.parametrize('heat',[-100.,-400.])
def test_conservative_partial_and_complete_freezing(heat):
    pond=SurfaceWater(2.,0.)
    out=jax.jit(lambda h:route_surface_water(pond,0.,273.15,0.,1800.,2.,heat_flux=h,freeze=True))(heat)
    assert out.valid
    assert out.frozen_water>0.
    assert abs(out.water_residual)<1e-10 and abs(out.energy_residual)<1e-6
    if heat==-100.:
        assert out.state.water>0. and out.water_temperature==273.15
    else:
        assert out.state.water==0. and out.water_temperature<273.15
    for snow in (SnowState(0.,0.,0.),SnowLayers(jnp.zeros(3),jnp.zeros(3),jnp.zeros(3))):
        merged,valid=add_surface_ice(snow,out.frozen_water,out.frozen_enthalpy)
        assert valid
        np.testing.assert_allclose(jnp.sum(merged.water)+out.state.water,2.,atol=1e-12)
        np.testing.assert_allclose(jnp.sum(merged.enthalpy)+out.state.enthalpy,heat*1800.,atol=1e-7)
        assert np.all(np.isfinite(decode_enthalpy(merged.water,merged.enthalpy).temperature))
    assert not route_surface_water(pond,0.,273.15,0.,1800.,2.,heat_flux=heat).valid


def test_layer_base_transfer_and_gradient():
    snow=SnowLayers(jnp.array([2.,3.,0.]),jnp.array([-700000.,-1100000.,0.]),jnp.array([.02,.03,0.]))
    out,valid=add_surface_ice(snow,1.,-333700.)
    assert valid
    np.testing.assert_allclose(out.water,[2.,4.,0.],atol=1e-14)
    f=lambda h:route_surface_water(SurfaceWater(2.,0.),0.,273.15,0.,1800.,2.,heat_flux=h,freeze=True).frozen_water
    eps=1e-3
    np.testing.assert_allclose(jax.jit(jax.grad(f))(-100.),(f(-100.+eps)-f(-100.-eps))/(2*eps),rtol=1e-8)
    out=jax.jit(lambda h:route_surface_water(SurfaceWater(2.,0.),0.,273.15,0.,1800.,2.,heat_flux=h,freeze=True))(jnp.array([-100.,-400.]))
    assert np.all(out.valid)
    assert not route_surface_water(SurfaceWater(0.,0.),0.,273.15,0.,1800.,2.,heat_flux=-1.,freeze=True).valid


def test_whole_land_pond_to_snow_freezing_closes_heat_and_water():
    from gpu_ctsm.driver.land import land_step
    from test_land import INPUT,FORCING,TRANSFER,physiology
    from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL,INTERCEPTION,AQUIFER
    t=jnp.array([268.,276.,278.,278.])
    total=INITIAL.soil.liquid
    liquid=supercooled_liquid(t,total,.45,GRID.thickness,120.,4.)
    state=INITIAL._replace(soil=SoilState(t,liquid,total-liquid),surface=SurfaceWater(2.,0.),
                          snow=SnowLayers(jnp.zeros(3),jnp.zeros(3),jnp.zeros(3)))
    run=jax.jit(lambda s:land_step(GRID,s,HYDRAULICS,THERMAL,
        FORCING._replace(rain=0.,air_temperature=268.,ground_shortwave=0.),
        INPUT._replace(air_temperature=268.,air_humidity=.001,incoming_longwave=240.,absorbed_shortwave=0.),
        TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
        phase_change_model='clapp_hornberger',pond_freezing=True))
    out=run(state)
    assert out.valid
    assert out.water.surface.frozen_water>0. and out.state.snow.water.sum()>0.
    assert abs(out.water.water_residual)<1e-8
    assert abs(out.energy_residual)<1e-4

    following=run(out.state)
    assert following.valid
    assert abs(following.water.water_residual)<1e-8
    assert abs(following.energy_residual)<1e-4
