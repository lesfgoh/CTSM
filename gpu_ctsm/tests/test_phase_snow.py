import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

from gpu_ctsm.biogeophys.phase_change import enthalpy,decode_enthalpy,supercooled_liquid,LATENT_FUSION
from gpu_ctsm.biogeophys.soil_grid import grid_from_interfaces
from gpu_ctsm.biogeophys.soil_phase import phase_heat_step
from gpu_ctsm.biogeophys.soil_thermal import SoilThermalParameters
from gpu_ctsm.biogeophys.soil_hydraulics import SoilHydraulics,root_profile
from gpu_ctsm.biogeophys.snow import snow_step
from gpu_ctsm.driver.soil_column import SoilBoundary,soil_column_step
from gpu_ctsm.state.soil import SoilState
from gpu_ctsm.state.hydrology import SnowState

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/hydrology_reference.json').read_text())


def test_analytic_phase_melt_freeze_and_enthalpy():
    total=jnp.full(4,10.)
    energy=jnp.array([-4e6,-7.*LATENT_FUSION,-3.*LATENT_FUSION,1e6])
    out=jax.jit(decode_enthalpy)(total,energy,1e5)
    assert np.all(out.valid)
    np.testing.assert_allclose(out.liquid+out.ice,total,atol=1e-14)
    np.testing.assert_allclose(enthalpy(out.temperature,out.liquid,out.ice,1e5),energy,atol=1e-8)
    np.testing.assert_allclose(out.temperature[1:3],273.15)
    np.testing.assert_allclose(out.ice[1:3],[7.,3.])
    gradient=jax.grad(lambda e:decode_enthalpy(10.,e,1e5).ice)(-3.*LATENT_FUSION)
    np.testing.assert_allclose(gradient,-1./LATENT_FUSION)


def test_source_supercooling_and_implicit_inverse_gradient():
    t=jnp.array([272.,268.,250.])
    liquid=supercooled_liquid(t,10.,.45,.1,120.,4.)
    np.testing.assert_allclose(liquid,REFERENCE['supercooled_liquid'],rtol=1e-13)
    energy=enthalpy(t,liquid,10.-liquid,1e5)
    decode=lambda e:decode_enthalpy(jnp.full(3,10.),e,1e5,model='clapp_hornberger',
        porosity=.45,thickness=.1,saturated_suction=120.,exponent=4.)
    out=jax.jit(decode)(energy)
    assert np.all(out.valid)
    np.testing.assert_allclose(out.temperature,t,atol=1e-11)
    scalar=lambda e:decode_enthalpy(10.,e,1e5,model='clapp_hornberger',porosity=.45,thickness=.1,saturated_suction=120.,exponent=4.).temperature
    grad=jax.grad(scalar)(energy[1]);eps=1.
    fd=(scalar(energy[1]+eps)-scalar(energy[1]-eps))/(2*eps)
    np.testing.assert_allclose(grad,fd,rtol=1e-6,atol=1e-12)


def test_near_liquidus_inverse_retains_latent_energy_precision():
    # Specify liquid mass, then derive Clapeyron T independently. Solving T
    # first and reconstructing mass loses latent energy at these temperatures.
    total=14.625
    liquid=total*jnp.array([.90,.95,.98,.99,.999])
    suction=120.*(liquid/22.5)**-4.
    temperature=273.15/(1.+9.80616*suction/(1000.*LATENT_FUSION))
    energy=enthalpy(temperature,liquid,total-liquid,55000.)
    decode=lambda e:decode_enthalpy(total,e,55000.,model='clapp_hornberger',
        porosity=.45,thickness=.05,saturated_suction=120.,exponent=4.)
    out=jax.jit(decode)(energy)
    assert jnp.all(out.valid)
    np.testing.assert_allclose(out.liquid,liquid,atol=1e-12,rtol=0.)
    np.testing.assert_allclose(out.temperature,temperature,atol=1e-12,rtol=0.)
    np.testing.assert_allclose(out.energy_residual,0.,atol=5e-8)
    response=lambda e:decode(e).liquid
    gradient=jax.jit(jax.grad(response))(energy[-1])
    numerical=(response(energy[-1]+1.)-response(energy[-1]-1.))/2.
    np.testing.assert_allclose(gradient,numerical,rtol=1e-6)


def test_ch_all_liquid_subfreezing_and_empty_soil_limits():
    # The source retention cap permits all liquid below freezing, up to the
    # liquidus. Do not force every negative-enthalpy state to contain ice.
    for total,temperature in [(10.,273.1499),(0.,268.),(10.,280.)]:
        energy=enthalpy(temperature,total,0.,55000.)
        out=decode_enthalpy(total,energy,55000.,model='clapp_hornberger',
            porosity=.45,thickness=.05,saturated_suction=120.,exponent=4.)
        assert out.valid and out.ice==0.
        np.testing.assert_allclose(out.temperature,temperature,atol=1e-12)


def test_implicit_heat_freezes_and_thaws_without_energy_loss():
    grid=grid_from_interfaces([0.,.1]);params=SoilThermalParameters(jnp.array([2e6]),jnp.array([2.]),jnp.array([.25]))
    initial=enthalpy(jnp.array([274.]),jnp.array([10.]),jnp.zeros(1),jnp.array([110000.]))
    solve=lambda e,flux:phase_heat_step(grid,jnp.array([10.]),e,jnp.array([.45]),params,flux,0.,3600.)
    frozen=jax.jit(solve)(initial,-100.)
    assert frozen.valid
    assert frozen.state.ice[0]>0.
    np.testing.assert_allclose(frozen.state.temperature,273.15)
    assert abs(frozen.energy_residual)<1e-6
    final_energy=enthalpy(frozen.state.temperature,frozen.state.liquid,frozen.state.ice,jnp.array([110000.]))
    thawed=solve(final_energy,200.)
    assert thawed.valid
    np.testing.assert_allclose(thawed.state.ice,0.)
    assert thawed.state.temperature[0]>273.15
    grad=jax.jit(jax.grad(lambda flux:solve(initial,flux).state.ice[0]))(-100.)
    np.testing.assert_allclose(grad,-3600./LATENT_FUSION,rtol=1e-12)


def test_frozen_soil_flow_and_supercooled_heat_column():
    grid=grid_from_interfaces([0.,.05,.2,.5,1.]);porosity=jnp.full(4,.45)
    params=SoilHydraulics(porosity,jnp.full(4,.002),jnp.full(4,120.),jnp.full(4,4.))
    t=jnp.array([268.,276.,278.,278.]);water=1000.*grid.thickness*porosity*.65
    liquid=supercooled_liquid(t,water,porosity,grid.thickness,params.saturated_suction,params.exponent)
    state=SoilState(t,liquid,water-liquid)
    boundary=SoilBoundary(0.,0.,0.,-5.,0.,273.15,278.)
    solve=jax.jit(lambda s:soil_column_step(grid,s,params,SoilThermalParameters(2e6,2.,.25),boundary,
        root_profile(grid.interfaces,7.,1.),-150000.,-500.,900.,phase_change_model='clapp_hornberger'))
    out=solve(state)
    assert out.valid
    assert out.state.ice[0]>0.
    assert abs(out.water.water_residual)<1e-8
    assert abs(out.energy_residual)<1e-5
    total=jnp.sum(out.state.liquid+out.state.ice)-jnp.sum(state.liquid+state.ice)
    np.testing.assert_allclose(total,-900.*out.water.interface_flux[-1],atol=1e-8)


def test_snow_accumulation_melt_refreeze_and_empty_bypass():
    empty=SnowState(0.,0.,0.)
    cold=jax.jit(snow_step)(empty,0.,.001,268.,273.,-20.,1800.)
    assert cold.valid
    assert cold.state.water>0. and cold.ice>0.
    assert cold.state.depth>0.
    assert abs(cold.water_residual)<1e-10
    assert abs(cold.energy_residual)<1e-5
    warm=snow_step(cold.state,0.,0.,280.,278.,1000.,1800.)
    assert warm.valid
    assert warm.drainage>0.
    assert abs(warm.energy_residual)<1e-5
    np.testing.assert_allclose(warm.state.water+warm.drainage*1800.,cold.state.water,atol=1e-12)
    bypass=snow_step(empty,.001,0.,280.,278.,30.,1800.)
    assert bypass.valid
    np.testing.assert_allclose(bypass.drainage,.001)
    np.testing.assert_allclose(bypass.drainage_temperature,280.)
    np.testing.assert_allclose(bypass.ground_heat,30.)
    refrozen=snow_step(empty,.001,0.,270.,270.,-10.,1800.)
    assert refrozen.valid
    assert refrozen.state.water>0.
    assert refrozen.ice>0.


def test_source_soil_phase_keeps_all_ice_below_freezing_and_limits_melt():
    from gpu_ctsm.biogeophys.phase_change import source_soil_phase

    run = jax.jit(lambda t: source_soil_phase(
        t, 0., 30., .012, 1800., porosity=.4, thickness=.1,
        saturated_suction=1000., exponent=8.))
    cold = run(272.)
    warm = run(274.)
    assert cold.valid and warm.valid
    assert (cold.temperature, cold.liquid, cold.ice) == (272., 0., 30.)
    assert 0. < warm.liquid < 30.
    np.testing.assert_allclose(warm.temperature, 273.15)
    np.testing.assert_allclose(warm.liquid + warm.ice, 30.)
    np.testing.assert_allclose(warm.energy_residual, 0., atol=1e-8)
