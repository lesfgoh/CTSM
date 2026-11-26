"""Intercepted snow, host optical memory and adaptive land transactions."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_vegetated_land import coupled,example
from test_radiation_clock import prepare
from gpu_ctsm.state.hydrology import CanopyWater
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock


def setup():
    p=prepare();clock=cold_radiation_clock(p.radiation_geometry)
    land=coupled.LAND._replace(land=coupled.LAND.land._replace(canopy=CanopyWater(0.,.05)),
        auxiliary=coupled.VegetationMemory(jnp.zeros(2),jnp.asarray(0.)))
    record=jax.tree.map(lambda x:x[24],coupled.records())
    t=jnp.asarray(270.);q=jnp.asarray(.002)
    record=record._replace(temperature=t,specific_humidity=q,longwave=jnp.asarray(300.),
        density=record.pressure/(287.04*t*(1.+.61*q)),
        potential_temperature=t*(100000./record.pressure)**(287.04/1004.64))
    return land,clock,record


def test_cold_land_host_records_and_rejected_optics_are_atomic():
    land,clock,record=setup()
    run=jax.jit(lambda state,memory,zenith:coupled.integrate_with_clock(state,example.INITIAL,
        record,record._replace(coszen=zenith),memory,False))
    rejected=run(land,clock,jnp.asarray(2.))
    assert not rejected.committed and rejected.clock.step==0
    jax.tree.map(np.testing.assert_array_equal,rejected.interval.state,land)
    jax.tree.map(np.testing.assert_array_equal,rejected.clock,clock)
    first=run(land,clock,record.coszen)
    assert first.committed and first.clock.step==1 and first.clock.updates==1
    assert first.interval.accepted_steps>2 and first.interval.state.auxiliary.snow_cover>0.
    assert abs(first.interval.water_residual)<1e-8 and abs(first.interval.energy_residual)<1e-4
    np.testing.assert_allclose(first.interval.integrated_rates.gross,0.,atol=0.)
    np.testing.assert_allclose(first.clock.geometry.canopy_snow,first.interval.state.auxiliary.snow_cover,rtol=0.,atol=0.)
    second=run(first.interval.state,first.clock,record.coszen)
    assert second.committed and second.clock.step==2 and second.clock.updates==1
    assert jnp.all(second.interval.integrated_rates.gross>0.)
    assert second.interval.state.land.canopy.snow<first.interval.state.land.canopy.snow
    assert abs(second.interval.water_residual)<1e-8 and abs(second.interval.energy_residual)<1e-4
    np.testing.assert_array_equal(second.clock.response.albedo,first.clock.response.albedo)


def test_cold_land_snow_to_next_optics_gradient():
    land,clock,record=setup()
    def response(snow):
        water=land.land._replace(canopy=CanopyWater(0.,snow))
        out=coupled.integrate_with_clock(land._replace(land=water),example.INITIAL,record,record,clock,False)
        return jnp.sum(out.clock.response.albedo)
    f=jax.jit(response);eps=1e-5
    analytic=jax.jit(jax.grad(response))(.05)
    numerical=(f(.05+eps)-f(.05-eps))/(2*eps)
    assert jnp.isfinite(analytic) and abs(analytic)>1e-5
    np.testing.assert_allclose(analytic,numerical,rtol=5e-3,atol=1e-8)
