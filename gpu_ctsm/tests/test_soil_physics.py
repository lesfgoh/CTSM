import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest

from gpu_ctsm.biogeophys.soil_grid import grid_from_interfaces
from gpu_ctsm.biogeophys.soil_hydraulics import SoilHydraulics,clapp_hornberger,root_profile,root_uptake
from gpu_ctsm.biogeophys.soil_thermal import SoilThermalParameters,thermal_properties,heat_diffusion_step
from gpu_ctsm.biogeophys.soil_water import richards_step,water_fluxes

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/soil_reference.json').read_text())
GRID=grid_from_interfaces([0.,.05,.2,.5,1.])
HYDRAULICS=SoilHydraulics(jnp.full(4,.45),jnp.full(4,.002),jnp.full(4,120.),jnp.full(4,4.))
THERMAL=SoilThermalParameters(2e6,2.,.25)
TEMPERATURE=jnp.array([300.,299.,298.,298.])
LIQUID=jnp.array([12.,42.,84.,140.])
SINK=jnp.array([1e-5,6e-6,3e-6,1e-6])


def test_compiled_ch_equations_and_roots():
    result=jnp.stack(clapp_hornberger(jnp.array([.3,.6,.9]),.002,120.,4.,.7),axis=-1)
    np.testing.assert_allclose(result,REFERENCE['hydraulics'],rtol=1e-13)
    roots=root_profile(GRID.interfaces,7.,1.)
    np.testing.assert_allclose(roots,REFERENCE['roots'],rtol=1e-13)
    np.testing.assert_allclose(roots,root_profile(GRID.interfaces,1.,7.),rtol=1e-14)
    np.testing.assert_allclose(root_profile(GRID.interfaces,7.,1.,active_layers=2)[2:],0.)
    assert np.all(np.isnan(root_profile(GRID.interfaces,7.,1.,active_layers=5)))
    uptake=root_uptake(jnp.full(4,-100.),TEMPERATURE,LIQUID/(1000.*GRID.thickness),HYDRAULICS.porosity,roots,.00002,-150000.,-500.)
    assert uptake.valid
    np.testing.assert_allclose(uptake.stress,1.)
    np.testing.assert_allclose(jnp.sum(uptake.sink),.00002)
    dry=root_uptake(jnp.full(4,-200000.),TEMPERATURE,jnp.ones(4)*.1,HYDRAULICS.porosity,roots,.00002,-150000.,-500.)
    assert dry.unmet_demand==.00002
    np.testing.assert_array_equal(dry.sink,0.)


@pytest.mark.parametrize('case',REFERENCE['heat'],ids=lambda c:str(c['capr']))
def test_compiled_thermal_properties_and_host_heat_matrix(case):
    prop=thermal_properties(GRID,TEMPERATURE,LIQUID,jnp.zeros(4),HYDRAULICS.porosity,THERMAL)
    assert prop.valid
    for name,key in [('heat_capacity','capacity'),('conductivity','conductivity'),('interface_conductance','conductance')]:
        np.testing.assert_allclose(getattr(prop,name),case[key],rtol=1e-13)
    result=heat_diffusion_step(GRID,TEMPERATURE,prop,30.,0.,1800.,surface_capr=case['capr'])
    assert result.valid
    np.testing.assert_allclose(result.temperature,case['temperature'],rtol=1e-13)
    assert abs(result.energy_residual)<1e-6
    if case['capr']==.34:assert abs(result.physical_energy_residual)>1.
    else:assert abs(result.physical_energy_residual)<1e-6


def test_heat_budget_batched_boundary_flux_and_gradient():
    prop=thermal_properties(GRID,TEMPERATURE,LIQUID,jnp.zeros(4),HYDRAULICS.porosity,THERMAL)
    result=jax.jit(lambda flux:heat_diffusion_step(GRID,TEMPERATURE,prop,flux,2.,1800.))(jnp.array([30.,-10.]))
    assert np.all(result.valid)
    np.testing.assert_allclose(result.physical_energy_residual,0.,atol=1e-7)
    loss=lambda flux:heat_diffusion_step(GRID,TEMPERATURE,prop,flux,0.,1800.).temperature[0]
    grad=jax.grad(loss)(30.)
    fd=(loss(30.001)-loss(29.999))/.002
    np.testing.assert_allclose(grad,fd,rtol=1e-7)
    cold=TEMPERATURE.at[0].set(270.)
    assert not heat_diffusion_step(GRID,cold,prop,0.,0.,1800.).valid


def test_independent_fortran_richards_root_and_water_budget():
    initial=water_fluxes(LIQUID,GRID,HYDRAULICS,.00009)
    np.testing.assert_allclose(initial,REFERENCE['water']['initial_flux'],rtol=1e-13)
    result=jax.jit(lambda water:richards_step(GRID,water,HYDRAULICS,.0001,.00001,SINK,1800.))(LIQUID)
    assert result.valid
    np.testing.assert_allclose(result.liquid,REFERENCE['water']['liquid'],atol=1e-9,rtol=1e-11)
    np.testing.assert_allclose(result.interface_flux,REFERENCE['water']['final_flux'],atol=1e-13,rtol=1e-10)
    assert abs(result.water_residual)<1e-8
    assert np.all(result.liquid>0.)


def test_water_implicit_gradient_batching_and_hydrostatic_equilibrium():
    loss=lambda k:richards_step(GRID,LIQUID,HYDRAULICS._replace(saturated_conductivity=jnp.full(4,k)),.0001,.00001,SINK,1800.).liquid[0]
    grad=jax.jit(jax.grad(loss))(.002)
    fd=(loss(.002001)-loss(.001999))/.000002
    np.testing.assert_allclose(grad,fd,rtol=1e-5)
    batch=richards_step(GRID,LIQUID,HYDRAULICS,jnp.array([.0001,.0002]),.00001,SINK,1800.)
    assert np.all(batch.valid)
    assert batch.liquid.shape==(2,4)
    # Constant total hydraulic head gives zero interior flow.
    psi=-2200.+1000.*GRID.centers
    equilibrium=1000.*GRID.thickness*.45*(120./jnp.abs(psi))**.25
    closed=richards_step(GRID,equilibrium,HYDRAULICS,0.,0.,jnp.zeros(4),1800.,bottom='impermeable')
    assert closed.valid
    np.testing.assert_allclose(closed.liquid,equilibrium,atol=1e-12)
    np.testing.assert_allclose(closed.interface_flux,0.,atol=1e-15)


def test_excess_infiltration_and_extraction_fail_without_mass_clipping_acceptance():
    flooded=richards_step(GRID,LIQUID,HYDRAULICS,1.,0.,jnp.zeros(4),1800.)
    assert not flooded.valid
    assert abs(flooded.water_residual)>1.
    dry=richards_step(GRID,LIQUID,HYDRAULICS,0.,0.,jnp.ones(4),1800.)
    assert not dry.valid
    assert np.any(np.abs(dry.layer_residual)>1.)


def test_richards_accepts_native_ice_only_cold_column_without_adding_water():
    zero = jnp.zeros_like(LIQUID)
    ice = .75 * 917. * GRID.thickness * HYDRAULICS.porosity
    step = richards_step(GRID, zero, HYDRAULICS, 0., 0., zero, 900.,
        bottom="impermeable", ice_mass=ice, ice_exponent=6.)
    assert step.valid
    np.testing.assert_array_equal(step.liquid, zero)
    np.testing.assert_array_equal(step.interface_flux, 0.)
    assert step.water_residual == 0.


def test_richards_redistributes_dry_surface_deficit_and_rejects_unpaid_demand():
    liquid = jnp.array([0.001, 2., 4., 8.])
    hydraulics = HYDRAULICS._replace(saturated_conductivity=jnp.full(4, 1e-12))
    sink = jnp.zeros_like(liquid)
    duration = 30.
    result = richards_step(
        GRID, liquid, hydraulics, 0., 1e-4, sink, duration,
        bottom="impermeable", redistribute_deficit=True,
    )
    assert result.valid
    assert result.liquid[0] == 0.
    assert result.interface_flux[1] < 0.
    np.testing.assert_allclose(
        result.liquid - liquid,
        duration * (result.interface_flux[:-1] - result.interface_flux[1:]),
        atol=1e-8,
    )

    def total_liquid(evaporation):
        return richards_step(
            GRID, liquid, hydraulics, 0., evaporation, sink, duration,
            bottom="impermeable", redistribute_deficit=True,
        ).liquid.sum()

    np.testing.assert_allclose(jax.grad(total_liquid)(1e-4), -duration, atol=1e-8)

    unpaid = richards_step(
        GRID, jnp.zeros_like(liquid), hydraulics, 0., 1e-4, sink, duration,
        bottom="impermeable", redistribute_deficit=True,
    )
    assert not unpaid.valid


def test_source_soil_heat_retains_initial_ice_without_external_heat():
    from gpu_ctsm.biogeophys.soil_thermal import source_soil_heat_step

    old = jnp.full(4, 272.)
    liquid = jnp.zeros(4)
    ice = LIQUID
    props = thermal_properties(GRID, old, liquid, ice, HYDRAULICS.porosity, THERMAL)
    result = jax.jit(lambda heat: source_soil_heat_step(
        GRID, old, liquid, ice, props, heat, 0., 1800.,
        porosity=HYDRAULICS.porosity, saturated_suction=HYDRAULICS.saturated_suction,
        exponent=HYDRAULICS.exponent))(0.)
    sensible, phase = result.sensible, result.phase
    assert sensible.valid and jnp.all(phase.valid)
    np.testing.assert_allclose(phase.temperature, old, atol=1e-12)
    np.testing.assert_array_equal(phase.liquid, liquid)
    np.testing.assert_array_equal(phase.ice, ice)
    np.testing.assert_allclose(result.physical_energy_residual, 0., atol=1e-9)


def test_source_soil_heat_accounts_for_changed_capacity_after_complete_melt():
    from gpu_ctsm.biogeophys.soil_thermal import source_soil_heat_step

    old = jnp.full(4, 272.)
    liquid = jnp.zeros(4)
    ice = LIQUID
    props = thermal_properties(GRID, old, liquid, ice, HYDRAULICS.porosity, THERMAL)
    result = source_soil_heat_step(
        GRID, old, liquid, ice, props, 3000., 0., 1800.,
        porosity=HYDRAULICS.porosity, saturated_suction=HYDRAULICS.saturated_suction,
        exponent=HYDRAULICS.exponent)
    assert result.sensible.valid and jnp.all(result.phase.valid)
    assert result.phase.ice[0] == 0.
    assert result.conservative_temperature[0] < result.phase.temperature[0]
    assert result.conservative_temperature[0] > 273.15
    assert result.physical_energy_residual > 60.
    np.testing.assert_allclose(result.conservative_energy_residual, 0., atol=1e-8)
