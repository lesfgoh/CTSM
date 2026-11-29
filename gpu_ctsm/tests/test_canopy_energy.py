import json
from functools import partial
from pathlib import Path

import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest

from gpu_ctsm.biogeophys.aerodynamics import AerodynamicParameters, canopy_transfer, litter_resistance
from gpu_ctsm.biogeophys.canopy_energy import (
    CanopyEnergyInputs, canopy_exchange, solve_canopy_energy, update_canopy_water)

CASES=json.loads((Path(__file__).parents[1]/'fixtures/energy_reference.json').read_text())['cases']


def configuration(case):
    inputs=CanopyEnergyInputs(**case['inputs'])
    transfer=canopy_transfer(3.,.3,.1,.12,.04,inputs.exposed_lai,inputs.exposed_sai,
        20.,.01,298.15,inputs.ground_temperature,AerodynamicParameters(.01,13.,.45,.004),
        undercanopy_stability=case['undercanopy_stability'])
    inputs=inputs._replace(litter_resistance=litter_resistance(transfer.leaf_air_speed,0.,.2,.05))
    return inputs,transfer


@partial(jax.jit,static_argnames=('model','max_iterations'))
def solve(inputs,transfer,model='beta',max_iterations=40):
    return solve_canopy_energy(inputs,transfer,lambda t,q:jnp.full_like(t,250.),
        inputs.air_temperature,soil_evaporation_model=model,max_iterations=max_iterations)


@pytest.mark.parametrize('case',CASES,ids=[c['name'] for c in CASES])
def test_compiled_ctsm_transfer_flux_and_water(case):
    inputs,transfer=configuration(case)
    assert transfer.valid
    np.testing.assert_allclose(jnp.stack(transfer[:6]),case['transfer'],rtol=1e-13)
    flux=canopy_exchange(case['trial_temperature'],case['trial_humidity'],250.,
        inputs,transfer,soil_evaporation_model=case['soil_evaporation_model'])
    assert flux.valid
    for name in flux._fields[:-1]:
        np.testing.assert_allclose(getattr(flux,name),case['expected'][name],rtol=2e-12,atol=2e-10,err_msg=name)
    water=update_canopy_water(inputs.liquid_water,inputs.snow_water,flux.wet_evaporation,
                              inputs.timestep,case['trial_temperature'])
    np.testing.assert_allclose(water, [case['expected']['liquid'],case['expected']['snow']],atol=1e-13)
    np.testing.assert_allclose(water.liquid+water.snow+flux.wet_evaporation*inputs.timestep,
                              inputs.liquid_water+inputs.snow_water,atol=1e-13)


@pytest.mark.parametrize('case',CASES,ids=[c['name'] for c in CASES])
def test_independent_fortran_fixed_transfer_roots(case):
    inputs,transfer=configuration(case)
    out=solve(inputs,transfer,model=case['soil_evaporation_model'])
    assert out.converged
    assert 0<int(out.iterations)<=40
    np.testing.assert_allclose(out.temperature,case['root']['temperature'],atol=1e-8,rtol=0.)
    np.testing.assert_allclose(out.canopy_humidity,case['root']['humidity'],atol=1e-11,rtol=0.)
    assert abs(out.exchange.energy_residual)<=1e-5
    assert abs(out.exchange.humidity_residual)<=1e-9
    assert out.water.liquid>=0. and out.water.snow>=0.
    np.testing.assert_allclose(out.water.liquid+out.water.snow+out.exchange.wet_evaporation*inputs.timestep,
                              inputs.liquid_water+inputs.snow_water,atol=1e-12)


def test_implicit_energy_gradient_and_independent_batches():
    inputs,transfer=configuration(CASES[0])
    def temperature(solar):
        return solve(inputs._replace(absorbed_shortwave=solar),transfer).temperature
    grad=jax.jit(jax.grad(temperature))(300.)
    eps=.01
    fd=(temperature(300.+eps)-temperature(300.-eps))/(2*eps)
    assert grad>0.
    np.testing.assert_allclose(grad,fd,rtol=1e-7)
    batch=inputs._replace(absorbed_shortwave=jnp.array([300.,100.]),air_temperature=jnp.array([298.15,295.15]))
    result=solve(batch,transfer)
    assert np.all(result.converged)
    for i in range(2):
        single=solve(inputs._replace(absorbed_shortwave=batch.absorbed_shortwave[i],air_temperature=batch.air_temperature[i]),transfer)
        np.testing.assert_allclose(result.temperature[i],single.temperature,atol=1e-10)


def test_canopy_air_heat_and_water_network_conservation():
    inputs,transfer=configuration(CASES[0])
    out=solve(inputs,transfer)
    f=out.exchange
    ground_heat=inputs.air_density*1004.64/transfer.heat_below*(inputs.ground_temperature-f.mixed_air_temperature)
    atmospheric_heat=inputs.air_density*1004.64/transfer.heat_above*(f.mixed_air_temperature-inputs.air_temperature)
    np.testing.assert_allclose(f.sensible_heat+ground_heat,atmospheric_heat,atol=1e-9)
    ggq=inputs.soil_evaporation_beta/(transfer.vapor_below+inputs.litter_resistance)
    ground_water=inputs.air_density*ggq*(inputs.ground_humidity-f.mixed_air_humidity)
    atmospheric_water=inputs.air_density/transfer.vapor_above*(f.mixed_air_humidity-inputs.air_humidity)
    np.testing.assert_allclose(f.evaporation+ground_water,atmospheric_water,atol=1e-12)


def test_dew_drought_and_store_depletion():
    dew_inputs,dew_transfer=configuration(CASES[2])
    dew=solve(dew_inputs,dew_transfer)
    assert dew.exchange.evaporation<0.
    assert dew.exchange.transpiration==0.
    assert dew.water.liquid>dew_inputs.liquid_water
    drought_inputs,drought_transfer=configuration(CASES[4])
    drought=solve(drought_inputs,drought_transfer)
    assert drought.exchange.transpiration==0.
    wet_inputs,wet_transfer=configuration(CASES[1])
    wet=solve(wet_inputs,wet_transfer)
    np.testing.assert_allclose(wet.water.liquid,0.,atol=1e-12)


def test_failure_flags_and_initial_guess_independence():
    inputs,transfer=configuration(CASES[0])
    assert not solve(inputs,transfer,max_iterations=1).converged
    assert not solve(inputs,transfer._replace(valid=False)).converged
    flux=canopy_exchange(300.,.015,250.,inputs._replace(liquid_water=-1.),transfer)
    assert not flux.valid
    a=solve_canopy_energy(inputs,transfer,lambda t,q:jnp.full_like(t,250.),290.,.01,energy_tolerance=1e-8,humidity_tolerance=1e-12)
    b=solve_canopy_energy(inputs,transfer,lambda t,q:jnp.full_like(t,250.),310.,.02,energy_tolerance=1e-8,humidity_tolerance=1e-12)
    assert a.converged and b.converged
    np.testing.assert_allclose(a.temperature,b.temperature,atol=1e-8,rtol=0.)
    with pytest.raises(ValueError,match='positive'):
        solve(inputs,transfer,max_iterations=0)


def hot_dry_problem(absorbed_shortwave=1100.):
    """Dry canopy over a hot ground: unconstrained root just above 340 K."""
    inputs=CanopyEnergyInputs(
        air_temperature=jnp.asarray(303.93),air_humidity=jnp.asarray(.0189),
        ground_temperature=jnp.asarray(344.),ground_humidity=jnp.asarray(.05),
        pressure=jnp.asarray(101325.),air_density=jnp.asarray(1.16),
        absorbed_shortwave=jnp.asarray(absorbed_shortwave),
        incoming_longwave=jnp.asarray(400.),canopy_emissivity=jnp.asarray(.85),
        ground_emissivity=jnp.asarray(.96),exposed_lai=jnp.asarray(1.5),
        exposed_sai=jnp.asarray(.3),wet_fraction=jnp.asarray(0.),
        btran=jnp.asarray(0.),liquid_water=jnp.asarray(0.),
        snow_water=jnp.asarray(0.),timestep=jnp.asarray(1800.),
        soil_evaporation_beta=jnp.asarray(.2),soil_vapor_resistance=jnp.asarray(100.))
    transfer=canopy_transfer(.6,.3,.1,.12,.04,inputs.exposed_lai,inputs.exposed_sai,
        20.,.01,inputs.air_temperature,inputs.ground_temperature,
        AerodynamicParameters(.01,13.,.45,.004))
    inputs=inputs._replace(litter_resistance=litter_resistance(transfer.leaf_air_speed,0.,.2,.05))
    return inputs,transfer


@partial(jax.jit,static_argnames=('bounds',))
def solve_bounds(inputs,transfer,bounds):
    return solve_canopy_energy(inputs,transfer,lambda t,q:jnp.full_like(t,250.),
        inputs.air_temperature,temperature_bounds=bounds)


def test_temperature_bounds_are_preserved_and_recover_dry_root():
    # Explicit nominal bounds must behave exactly like the unchanged default.
    inputs,transfer=hot_dry_problem()
    default=solve(inputs,transfer)
    explicit=solve_bounds(inputs,transfer,(230.,340.))
    assert not default.converged and not explicit.converged
    np.testing.assert_array_equal(default.temperature,explicit.temperature)
    np.testing.assert_allclose(explicit.temperature,340.,atol=1e-12)
    # An explicit bound is honoured exactly, never silently widened.
    tight=solve_bounds(inputs,transfer,(230.,341.))
    assert not tight.converged
    np.testing.assert_allclose(tight.temperature,341.,atol=1e-12)
    # Bounds above the 350 K numerical cap are still rejected.
    with pytest.raises(ValueError,match='bounds'):
        solve_bounds(inputs,transfer,(230.,351.))
    # The opt-in cap recovers the true root with the original tolerances.
    recovered=solve_bounds(inputs,transfer,(230.,350.))
    assert recovered.converged
    assert 340.<float(recovered.temperature)<350.
    assert 0<int(recovered.iterations)<40
    assert abs(recovered.exchange.energy_residual)<=1e-5
    assert abs(recovered.exchange.humidity_residual)<=1e-9
    assert abs(float(explicit.exchange.energy_residual))>1e-5


def test_recovered_dry_root_implicit_temperature_gradient():
    inputs,transfer=hot_dry_problem()
    def temperature(solar):
        return solve_bounds(inputs._replace(absorbed_shortwave=solar),
                            transfer,(230.,350.)).temperature
    grad=jax.jit(jax.grad(temperature))(1100.)
    eps=.1
    fd=(temperature(1100.+eps)-temperature(1100.-eps))/(2*eps)
    assert grad>0.
    np.testing.assert_allclose(grad,fd,rtol=1e-6)


def test_phase_priority_update():
    # Exhaust the preferred phase and draw the remainder from the other.
    np.testing.assert_allclose(update_canopy_water(.02,.03,.04/1800.,1800.,280.),[0.,.01],atol=1e-15)
    np.testing.assert_allclose(update_canopy_water(.02,.03,.04/1800.,1800.,265.),[.01,0.],atol=1e-15)
    np.testing.assert_allclose(update_canopy_water(.02,.03,-.01/1800.,1800.,265.),[.02,.04],atol=1e-15)
