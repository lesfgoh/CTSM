import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.unresolved_snow import decode_saturated_unresolved_snow,decode_unresolved_snow
from gpu_ctsm.biogeophys.phase_change import enthalpy,supercooled_liquid,CP_WATER,LATENT_FUSION


def decode(water,snow,energy):
    return decode_saturated_unresolved_snow(water,snow,energy,55000.,.45,.05,120.,4.)


@pytest.mark.parametrize('temperature',[260.,268.,273.15,280.])
def test_saturated_phase_exports_liquid_at_shared_temperature(temperature):
    total=25.;snow=.8
    liquid=min(float(supercooled_liquid(temperature,total,.45,.05,120.,4.)),22.5)
    # Pore volume is fixed; compute the maximum ice mass independently.
    ice=917.*(.45*.05-liquid/1000.) if temperature<273.15 else 0.
    excess=total-liquid-ice
    snow_ice=snow if temperature<=273.15 else 0.
    energy=enthalpy(temperature,liquid,ice,55000.)+enthalpy(temperature,0.,snow_ice)
    energy+=CP_WATER*excess*(temperature-273.15)
    out=jax.jit(decode)(total,snow,energy)
    assert out.valid
    np.testing.assert_allclose(out.phase.temperature,temperature,atol=1e-10)
    np.testing.assert_allclose([out.phase.liquid,out.phase.ice,out.excess_water],
        [liquid,ice,excess],atol=1e-10)
    np.testing.assert_allclose(out.phase.liquid/1000.+out.phase.ice/917.,.45*.05,atol=1e-12)
    assert abs(out.phase.energy_residual)<1e-5 and abs(out.water_residual)<1e-10


@pytest.mark.parametrize('energy',[-4e6,-.4*333700.,0.,2e5])
def test_no_overflow_matches_existing_shared_phase(energy):
    out=decode(10.,.8,energy)
    expected=decode_unresolved_snow(10.,.8,energy,55000.,.45,.05,120.,4.)
    assert out.valid and expected.valid
    assert out.excess_water==0.
    for name in ['temperature','liquid','ice','snow_ice','snow_enthalpy','meltwater']:
        np.testing.assert_allclose(getattr(out.phase,name),getattr(expected,name),atol=1e-7)


def test_cold_overflow_gradient_batch_and_invalid_energy():
    energy=-4e6
    response=lambda e:decode(25.,.8,e).phase.temperature
    gradient=jax.jit(jax.grad(response))(energy)
    np.testing.assert_allclose(gradient,(response(energy+1.)-response(energy-1.))/2.,rtol=1e-6,atol=1e-10)
    out=jax.jit(decode)(jnp.array([10.,25.]),.8,energy)
    assert jnp.all(out.valid) and out.excess_water[0]==0. and out.excess_water[1]>0.
    assert not decode(25.,.8,-1e10).valid


def test_empty_snow_and_partial_melt_endpoints():
    for snow,energy in [(0.,0.),(.8,-LATENT_FUSION*.4)]:
        out=decode(25.,snow,energy)
        assert out.valid
        np.testing.assert_allclose(out.excess_water,2.5,atol=1e-12)
        np.testing.assert_allclose(out.phase.snow_ice,snow if snow==0. else .4,atol=1e-12)
    gradient=jax.grad(lambda e:decode(25.,0.,e).phase.temperature)(0.)
    # Use the warm branch at the no-snow endpoint, retaining its right derivative.
    np.testing.assert_allclose(gradient,1./(55000.+CP_WATER*25.),rtol=1e-12)


def test_subfreezing_all_liquid_soil_with_unresolved_ice():
    # CH permits all soil water to remain liquid slightly below freezing;
    # the separate snow reservoir remains ice at their shared temperature.
    temperature=273.;water=5.;snow=.5;dry=55000.
    assert supercooled_liquid(temperature,water,.45,.05,120.,4.)==water
    energy=enthalpy(temperature,water,0.,dry)+enthalpy(temperature,0.,snow)
    out=jax.jit(decode)(water,snow,energy)
    assert out.valid
    np.testing.assert_allclose(out.phase.temperature,temperature,atol=1e-12)
    np.testing.assert_allclose([out.phase.liquid,out.phase.ice,out.phase.snow_ice],[water,0.,snow],atol=1e-12)
    slope=jax.grad(lambda heat:decode(water,snow,heat).phase.temperature)(energy)
    np.testing.assert_allclose(slope,1./(dry+4188.*water+2117.27*snow),rtol=1e-12)
