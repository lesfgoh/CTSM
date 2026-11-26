import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.snow_representation import snow_layer_decision,activate_unresolved_snow,collapse_snow_layers
from gpu_ctsm.biogeophys.phase_change import enthalpy,supercooled_liquid
from gpu_ctsm.biogeophys.unresolved_snow import decode_unresolved_snow
from gpu_ctsm.state.hydrology import SnowState,SnowLayers
from gpu_ctsm.state.soil import SoilState
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/snow_representation_reference.json').read_text())
SOIL=SoilState(jnp.array([280.,285.]),jnp.array([10.,20.]),jnp.zeros(2))
CASES=[(0,1.,.5,.019),(0,1.,.5,.02),(0,1.,.5,.021),(1,1.,.5,.019),
       (1,.4,1.,.02),(1,1.,1.,.02),(1,0.,0.,0.),(0,1.,0.,.05),(2,1.,1.,.02)]

@pytest.mark.parametrize('index',range(9))
def test_source_activation_and_collapse_decisions(index):
    out=jax.jit(snow_layer_decision)(*CASES[index],.01)
    assert out.valid
    np.testing.assert_allclose([out.activate,out.collapse,out.column_depth],REFERENCE['decisions'][index],atol=1e-14)
    assert bool(out.resolved)==((CASES[index][0]>0 and not out.collapse) or bool(out.activate))


@pytest.mark.parametrize('index,ice,liquid',[(0,1.,0.),(1,.8,.2),(2,0.,1.)])
def test_source_collapse_mass_and_conservative_heat_extension(index,ice,liquid):
    snow=SnowLayers(jnp.array([ice+liquid,0.,0.]),jnp.array([enthalpy(273.15,liquid,ice),0.,0.]),jnp.array([.005,0.,0.]))
    out=jax.jit(collapse_snow_layers)(snow,SOIL,55000.,True,top_liquid_capacity=10.1)
    assert out.valid
    np.testing.assert_allclose([out.snow.water.sum(),out.soil.liquid[0]],REFERENCE['collapse_water'][index],atol=1e-12)
    assert abs(out.water_residual)<1e-10 and abs(out.energy_residual)<1e-6
    assert bool(out.requires_redistribution)==(liquid>.1)
    np.testing.assert_allclose(out.snow.enthalpy.sum(),-333700.*ice,atol=1e-8)
    if ice==0.:assert out.snow.depth.sum()==0.


def test_activation_preserves_ice_energy_and_clears_unused_slots():
    snow=SnowLayers(jnp.array([.4,.6,0.]),enthalpy(jnp.array([268.,270.,273.15]),0.,jnp.array([.4,.6,0.])),jnp.array([.002,.003,0.]))
    out=jax.jit(activate_unresolved_snow)(snow,True)
    assert out.valid
    np.testing.assert_allclose(out.state.water,[1.,0.,0.],atol=1e-14)
    np.testing.assert_allclose(out.state.enthalpy.sum(),snow.enthalpy.sum(),atol=1e-8)
    np.testing.assert_allclose(out.state.depth,[.005,0.,0.],atol=1e-14)
    assert not activate_unresolved_snow(SnowState(1.,0.,.005),True).valid


def test_collapse_shared_phase_composition_and_gradient_batches():
    snow=SnowLayers(jnp.array([1.,0.]),jnp.array([-333700.*.8,0.]),jnp.array([.005,0.]))
    total=10.;liquid=supercooled_liquid(268.,total,.45,.05,120.,4.)
    soil=SOIL._replace(temperature=SOIL.temperature.at[0].set(268.),
        liquid=SOIL.liquid.at[0].set(liquid),ice=SOIL.ice.at[0].set(total-liquid))
    out=collapse_snow_layers(snow,soil,55000.,True)
    assert out.valid
    combined=enthalpy(out.soil.temperature[0],out.soil.liquid[0],out.soil.ice[0],55000.)+out.snow.enthalpy.sum()
    phase=decode_unresolved_snow(out.soil.liquid[0]+out.soil.ice[0],out.snow.water.sum(),
        combined,55000.,.45,.05,120.,4.)
    assert phase.valid
    np.testing.assert_allclose(phase.liquid+phase.ice+phase.snow_ice+phase.meltwater,11.,atol=1e-12)
    f=lambda energy:collapse_snow_layers(snow._replace(enthalpy=snow.enthalpy.at[0].set(energy)),
        SOIL,55000.,True).soil.temperature[0]
    energy=-333700.*.8;eps=1.
    np.testing.assert_allclose(jax.jit(jax.grad(f))(energy),(f(energy+eps)-f(energy-eps))/(2*eps),rtol=1e-6,atol=1e-10)
    batch=jax.tree.map(lambda x:jnp.stack((x,x)),snow)
    result=jax.jit(collapse_snow_layers)(batch,SOIL,55000.,jnp.array([True,False]))
    assert np.all(result.valid)
    np.testing.assert_allclose(result.snow.water[1],snow.water,atol=1e-14)
    np.testing.assert_allclose(result.soil.liquid[1],SOIL.liquid,atol=1e-14)


def test_collapse_excess_liquid_routes_water_and_heat_without_clipping():
    from gpu_ctsm.biogeophys.saturation import redistribute_saturation
    snow=SnowState(1.,-333700.*.8,.005)
    out=collapse_snow_layers(snow,SOIL,55000.,True,top_liquid_capacity=10.1)
    assert out.valid and out.requires_redistribution and out.soil.liquid[0]>10.1
    soil_energy=enthalpy(out.soil.temperature[0],out.soil.liquid[0],out.soil.ice[0],55000.)
    routed=redistribute_saturation(jnp.array([out.soil.liquid[0]]),jnp.zeros(1),jnp.array([soil_energy]),
        jnp.array([10.1]),jnp.array([55000.]))
    assert routed.valid
    np.testing.assert_allclose(routed.liquid.sum()+out.snow.water+routed.surface_water,11.,atol=1e-12)
    original=enthalpy(SOIL.temperature[0],SOIL.liquid[0],0.,55000.)+snow.enthalpy
    np.testing.assert_allclose(routed.enthalpy.sum()+routed.surface_enthalpy+out.snow.enthalpy,original,atol=1e-6)


def test_thresholds_are_discrete_and_invalid_geometry_is_reported():
    out=snow_layer_decision(jnp.array([0,0]),1.,jnp.array([.5-1e-12,.5+1e-12]),.02,.01)
    np.testing.assert_array_equal(out.activate,[False,True])
    assert not snow_layer_decision(1.,1.,.5,.02,.01).valid
    assert not snow_layer_decision(1,1.,1.,0.,.01).valid
    assert not activate_unresolved_snow(SnowState(1.,-1e9,.005),True).valid
    zero_area=snow_layer_decision(0,1.,0.,.05,.01)
    assert zero_area.valid and not zero_area.density_defined and not zero_area.activate
