import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.phase_change import enthalpy,supercooled_liquid
from gpu_ctsm.biogeophys.unresolved_snow import decode_unresolved_snow
from gpu_ctsm.biogeophys.soil_phase import phase_heat_step
from gpu_ctsm.biogeophys.soil_grid import grid_from_interfaces
from gpu_ctsm.biogeophys.soil_thermal import SoilThermalParameters
from gpu_ctsm.state.hydrology import SnowState
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/unresolved_snow_reference.json').read_text())
GRID=grid_from_interfaces([0.,.1])
THERMAL=SoilThermalParameters(2e6,2.,.25)
DRY=2e6*.55*.1


def invert(energy,snow=1.):
    return decode_unresolved_snow(10.,snow,energy,DRY,.45,.1,120.,4.)


@pytest.mark.parametrize('energy',[-2e6,-333700.,-150000.,0.,150000.])
def test_shared_temperature_mass_heat_and_local_phase(energy):
    out=jax.jit(invert)(energy)
    assert out.valid
    np.testing.assert_allclose(out.liquid+out.ice,10.,atol=1e-14)
    np.testing.assert_allclose(out.snow_ice+out.meltwater,1.,atol=1e-14)
    assert abs(out.energy_residual)<1e-5
    if energy < -333700.:
        assert out.temperature<273.15 and out.snow_ice==1.
    elif energy <=0.:
        assert out.temperature==273.15 and out.ice==0.
    else:
        assert out.temperature>273.15 and out.snow_ice==0.


@pytest.mark.parametrize('case,heat',[(0,0.),(1,10.),(2,400.)])
def test_source_melt_amount_depth_and_remaining_energy(case,heat):
    snow=SnowState(1.,-333700.,.005)
    out=jax.jit(lambda:phase_heat_step(GRID,jnp.array([10.]),jnp.zeros(1),.45,THERMAL,
        heat,0.,1800.,phase_model='clapp_hornberger',saturated_suction=120.,exponent=4.,
        unresolved_snow=snow))()
    assert out.valid
    ref=REFERENCE['cases'][case]
    np.testing.assert_allclose(out.unresolved_snow.water,ref[1],atol=1e-10)
    np.testing.assert_allclose(out.unresolved_snow.depth,ref[2],atol=1e-12)
    np.testing.assert_allclose(out.snow_melt/1800.,ref[3],atol=1e-12)
    assert abs(out.energy_residual)<1e-5
    if case==2:
        # Source returns the residual heat for soil ice/sensible warming.
        expected=273.15+1800.*ref[5]/(DRY+4188.*10.)
        np.testing.assert_allclose(out.state.temperature[0],expected,atol=1e-8)
    np.testing.assert_allclose(ref[0]-200000.,2117.27,atol=1e-10)


def test_extra_ice_heat_capacity_and_cold_gradient():
    def cold_energy(t,snow):
        liquid=supercooled_liquid(t,10.,.45,.1,120.,4.)
        return enthalpy(t,liquid,10.-liquid,DRY)+enthalpy(t,0.,snow)
    np.testing.assert_allclose(jax.grad(lambda t:cold_energy(t,2.))(268.)
        -jax.grad(lambda t:cold_energy(t,0.))(268.),2.*2117.27,rtol=1e-13)
    energy=cold_energy(268.,1.)
    eps=1.
    np.testing.assert_allclose(jax.grad(lambda e:invert(e).temperature)(energy),
        (invert(energy+eps).temperature-invert(energy-eps).temperature)/(2*eps),rtol=1e-6)
    batch=jax.jit(invert)(jnp.array([-2e6,-100000.,100000.]))
    assert np.all(batch.valid)
    assert not invert(-1e5,snow=-1.).valid


def test_cold_soil_and_new_ice_mix_conservatively_without_extra_water():
    t=268.;liquid=supercooled_liquid(t,10.,.45,.1,120.,4.)
    soil_e=enthalpy(t,liquid,10.-liquid,DRY)
    out=phase_heat_step(GRID,jnp.array([10.]),jnp.array([soil_e]),.45,THERMAL,
        0.,0.,1800.,phase_model='clapp_hornberger',saturated_suction=120.,exponent=4.,
        unresolved_snow=SnowState(1.,-333700.,.005))
    assert out.valid and 268.<out.state.temperature[0]<273.15
    assert out.snow_melt==0.
    np.testing.assert_allclose(out.unresolved_snow.enthalpy,
        enthalpy(out.state.temperature[0],0.,1.),atol=1e-8)
    assert abs(out.energy_residual)<1e-5


def test_meltwater_surface_route_completes_mass_and_heat_ledger():
    from gpu_ctsm.biogeophys.surface_water import route_surface_water
    from gpu_ctsm.state.hydrology import SurfaceWater
    out=phase_heat_step(GRID,jnp.array([10.]),jnp.zeros(1),.45,THERMAL,400.,0.,1800.,
        phase_model='clapp_hornberger',saturated_suction=120.,exponent=4.,
        unresolved_snow=SnowState(1.,-333700.,.005))
    pond=route_surface_water(SurfaceWater(0.,0.),out.snow_melt/1800.,273.15,0.,1800.,2.)
    assert out.valid and pond.valid
    np.testing.assert_allclose(out.state.liquid.sum()+out.state.ice.sum()+out.unresolved_snow.water+pond.state.water,11.,atol=1e-12)
    final=enthalpy(out.state.temperature[0],out.state.liquid[0],out.state.ice[0],DRY)+out.unresolved_snow.enthalpy+pond.state.enthalpy
    np.testing.assert_allclose(final+333700.,400.*1800.,atol=1e-6)


def test_empty_unresolved_reservoir_matches_existing_soil_heat_and_batches():
    def run(mass):
        return phase_heat_step(GRID,jnp.array([10.]),jnp.zeros(1),.45,THERMAL,10.,0.,1800.,
            phase_model='clapp_hornberger',saturated_suction=120.,exponent=4.,
            unresolved_snow=SnowState(mass,-333700.*mass,.005*mass))
    baseline=phase_heat_step(GRID,jnp.array([10.]),jnp.zeros(1),.45,THERMAL,10.,0.,1800.,
        phase_model='clapp_hornberger',saturated_suction=120.,exponent=4.)
    empty=jax.jit(run)(0.)
    assert empty.valid and baseline.valid
    np.testing.assert_allclose(empty.state,baseline.state,atol=1e-10)
    batch=jax.jit(run)(jnp.array([.1,1.]))
    assert np.all(batch.valid) and batch.state.temperature.shape==(2,1)
    assert not run(-1.).valid


def test_multilayer_bedrock_shared_snow_conduction_and_mass_gradient():
    grid=grid_from_interfaces([0.,.05,.2,.5,1.,2.])
    total=jnp.array([10.,30.,50.,80.,0.])
    temperature=jnp.array([268.,270.,275.,278.,280.])
    liquid=supercooled_liquid(temperature,total,.45,grid.thickness,120.,4.)
    dry=jnp.array([.55,.55,.55,.55,1.])*2e6*grid.thickness
    old=enthalpy(temperature,liquid,total-liquid,dry)
    def run(mass):
        return phase_heat_step(grid,total,old,.45,THERMAL,25.,0.,1800.,
            phase_model='clapp_hornberger',saturated_suction=120.,exponent=4.,
            hydrologic_layers=4,unresolved_snow=SnowState(mass,enthalpy(270.,0.,mass),.005*mass))
    out=jax.jit(run)(.2)
    assert out.valid
    assert out.state.liquid[-1]==0. and out.state.ice[-1]==0.
    assert out.state.temperature.shape==(5,) and out.interface_flux.shape==(6,)
    assert abs(out.energy_residual)<1e-5
    np.testing.assert_allclose(out.unresolved_snow.water+out.snow_melt,.2,atol=1e-12)
    f=lambda m:run(m).state.temperature[0]
    eps=1e-4
    np.testing.assert_allclose(jax.jit(jax.grad(f))(.2),(f(.2+eps)-f(.2-eps))/(2*eps),rtol=1e-5,atol=1e-8)


def test_empty_snow_at_freezing_retains_soil_temperature_tangent():
    expected=1./(DRY+4188.*10.)
    derivative=jax.grad(lambda e:invert(e,snow=0.).temperature)(0.)
    np.testing.assert_allclose(derivative,expected,rtol=1e-13)
    def heat(flux,snow):
        out=phase_heat_step(GRID,jnp.array([10.]),jnp.zeros(1),.45,THERMAL,flux,0.,1800.,
            phase_model='clapp_hornberger',saturated_suction=120.,exponent=4.,unresolved_snow=snow)
        return out.state.temperature[0]
    actual=jax.jit(jax.grad(lambda flux:heat(flux,SnowState(0.,0.,0.))))(0.)
    baseline=jax.grad(lambda flux:heat(flux,None))(0.)
    np.testing.assert_allclose(actual,baseline,rtol=1e-12)
