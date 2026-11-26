import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.saturation import redistribute_saturation
from gpu_ctsm.driver.soil_column import soil_column_step,explicit_soil_state,SoilBoundary
from test_soil_column import GRID,PARAMS,THERMAL,ROOTS

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/saturation_reference.json').read_text())
CAPACITY=jnp.array([22.5,60.,105.,150.])
DRY=2e6*jnp.array([.55,.6,.65,.7])*GRID.thickness
TEMP=jnp.array([280.,285.,290.,300.])
CASES=jnp.array([[10.,20.,30.,40.],[10.,20.,100.,200.],
                 [30.,70.,130.,180.],[22.5,60.,105.,150.]])


def redistribute(liquid,ice=0.):
    energy=(DRY+4188.*liquid+2117.27*ice)*(TEMP-273.15)-333700.*ice
    return redistribute_saturation(liquid,ice,energy,CAPACITY,DRY)


@pytest.mark.parametrize('case',range(4))
def test_source_mass_and_separate_surface_export(case):
    out=jax.jit(redistribute)(CASES[case])
    assert out.valid
    before_surface=out.liquid.at[0].add(out.surface_water)
    np.testing.assert_allclose(before_surface,REFERENCE['liquid_before_surface_export'][case],atol=1e-12)
    assert abs(out.water_residual)<1e-10 and abs(out.energy_residual)<1e-6
    liquid=np.array(CASES[case]);energy=(np.array(DRY)+4188.*liquid)*(np.array(TEMP)-273.15)
    upward=[];heat=[]
    for k in range(3,-1,-1):
        offset=energy[k]/(DRY[k]+4188.*liquid[k])
        excess=max(liquid[k]-CAPACITY[k],0.)
        exported=4188.*excess*offset
        liquid[k]-=excess;energy[k]-=exported
        upward.append(excess);heat.append(exported)
        if k:
            liquid[k-1]+=excess;energy[k-1]+=exported
    np.testing.assert_allclose(out.liquid,liquid,atol=1e-12)
    np.testing.assert_allclose(out.enthalpy,energy,rtol=1e-14,atol=1e-8)
    np.testing.assert_allclose(out.upward_water,upward[::-1],atol=1e-12)
    np.testing.assert_allclose(out.upward_enthalpy,heat[::-1],atol=1e-8)


def test_batch_gradients_and_invalid_storage():
    out=jax.jit(redistribute)(CASES)
    assert np.all(out.valid)
    loss=lambda bottom:redistribute(CASES[2].at[-1].set(bottom)).surface_enthalpy
    eps=1e-3
    np.testing.assert_allclose(jax.grad(loss)(180.),(loss(180.+eps)-loss(180.-eps))/(2*eps),rtol=1e-8)
    frozen=redistribute(CASES[2],jnp.array([1.,2.,3.,4.]))
    assert frozen.valid and abs(frozen.energy_residual)<1e-6
    assert not redistribute(CASES[0].at[0].set(-1.)).valid
    assert not redistribute_saturation(CASES[0],0.,jnp.zeros(4),-CAPACITY,DRY).valid


def test_saturated_column_accepts_only_accounted_excess_and_closes_heat():
    initial=explicit_soil_state(GRID,PARAMS.porosity,TEMP,1.)
    boundary=SoilBoundary(.001,0.,0.,0.,0.,295.,295.)
    def run(rain,enabled):
        return soil_column_step(GRID,initial,PARAMS,THERMAL,boundary._replace(infiltration=rain),
            ROOTS,-150000.,-500.,1800.,bottom='impermeable',equilibrium_water_table=0.,
            saturation_excess=enabled)
    assert not jax.jit(lambda r:run(r,False))(.001).valid
    out=jax.jit(lambda r:run(r,True))(.001)
    assert out.valid
    np.testing.assert_allclose(out.state.liquid,initial.liquid,atol=1e-9)
    np.testing.assert_allclose(out.saturation.surface_water,1.8,atol=1e-9)
    assert abs(out.energy_residual)<1e-5
    loss=lambda rain:run(rain,True).saturation.surface_enthalpy
    eps=1e-7
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(.001),
        (loss(.001+eps)-loss(.001-eps))/(2*eps),rtol=1e-6)


def test_coupled_saturated_rain_routes_to_pond_and_runoff_with_land_heat():
    from gpu_ctsm.driver.land import land_step
    from gpu_ctsm.driver.water_cycle import water_cycle_step,total_water
    from test_land import INPUT,FORCING,TRANSFER,physiology
    from test_water_cycle import INITIAL,INTERCEPTION,AQUIFER,BOUNDARY
    initial=INITIAL._replace(soil=explicit_soil_state(GRID,PARAMS.porosity,TEMP,1.))
    boundary=BOUNDARY._replace(rain=.01,soil_evaporation=0.,transpiration=0.,air_temperature=295.)
    def water_run(ponding):
        return water_cycle_step(GRID,initial,PARAMS,THERMAL,boundary,ROOTS,-150000.,-500.,
            1.5,.3,1800.,INTERCEPTION,AQUIFER,hydrologic_bottom='impermeable',
            saturation_excess=True,maximum_ponding=ponding)
    for ponding in (0.,2.):
        out=jax.jit(water_run)(ponding)
        assert out.valid
        assert out.soil.saturation.surface_water>0.
        assert out.saturation_surface.runoff>0.
        np.testing.assert_allclose(out.state.surface.water,ponding,atol=1e-10)
        np.testing.assert_allclose(total_water(out.state)-total_water(initial),
            1800.*(boundary.rain-out.runoff-out.aquifer.baseflow),atol=1e-9)
    def land_run(rain):
        return land_step(GRID,initial,PARAMS,THERMAL,
            FORCING._replace(rain=rain,air_temperature=295.),
            INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
            phase_change_model=None,hydrologic_bottom='impermeable',saturation_excess=True)
    out=jax.jit(land_run)(.01)
    assert out.valid
    assert out.water.saturation_surface.runoff>0.
    assert abs(out.water.water_residual)<1e-8
    assert abs(out.energy_residual)<1e-4


@pytest.mark.parametrize('phase',[None,'clapp_hornberger'])
def test_saturation_with_hydrologic_prefix_and_dry_bedrock(phase):
    from gpu_ctsm.biogeophys.soil_domain import hydrologic_grid
    from gpu_ctsm.biogeophys.soil_hydraulics import root_profile
    temperatures=jnp.array([285.,285.,285.,268. if phase else 285.])
    state=explicit_soil_state(GRID,PARAMS.porosity,temperatures,1.,hydrologic_layers=3)
    roots=root_profile(hydrologic_grid(GRID,3).interfaces,7.,1.)
    boundary=SoilBoundary(.001,0.,0.,0.,0.,290.,290.)
    out=jax.jit(lambda:soil_column_step(GRID,state,PARAMS,THERMAL,boundary,roots,
        -150000.,-500.,1800.,hydrologic_layers=3,phase_change_model=phase,
        equilibrium_water_table=0.,saturation_excess=True))()
    assert out.valid
    assert out.state.liquid[-1]==0. and out.state.ice[-1]==0.
    assert out.saturation.liquid.shape==(3,)
    assert out.heat.interface_flux.shape==(5,)
    np.testing.assert_allclose(out.saturation.surface_water,1.8,atol=1e-8)
    assert abs(out.energy_residual)<1e-5
