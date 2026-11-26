import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.state.evolving_land import EvolvingLandState
from gpu_ctsm.state.snow_cover import SnowCoverState
from gpu_ctsm.driver.evolving_land import evolving_land_step
from gpu_ctsm.driver.evolving_interval import evolving_interval_step,interval_proposal
from gpu_ctsm.driver.snow_record import initialize_evolving_snow,snow_record_rates,snow_record_rate_template
from gpu_ctsm.driver.land import land_enthalpy
from test_source_snow_land import LAYERED,PARAMETERS
from test_evolving_land import PARAMS,EMISS
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology

START=initialize_evolving_snow(EvolvingLandState(LAYERED,SnowCoverState(.4,.4,.09,100.),0.),54.)


def advance(state=START,dt=60.,solar=1.):
    return evolving_land_step(GRID,state,HYDRAULICS,THERMAL,FORCING,INPUT,TRANSFER,
        physiology,ROOTS,-150000.,-500.,dt,INTERCEPTION,AQUIFER,PARAMS,
        jnp.array([50.,20.,30.])*solar,EMISS,source_topology_parameters=PARAMETERS)


def integrate(state=START,solar=1.,attempts=8,reject_long=False):
    def step(old,time,dt):
        out=advance(old,dt,solar)
        proposal=interval_proposal(out,FORCING,rates=snow_record_rates(out))
        return proposal._replace(valid=proposal.valid&((dt<=60.)|~jnp.asarray(reject_long)))
    energy=lambda state:land_enthalpy(GRID,state.land,HYDRAULICS.porosity,THERMAL)
    return evolving_interval_step(step,state,120.,energy,minimum_timestep=60.,
        maximum_timestep=120. if reject_long else 60.,max_attempts=attempts,
        rate_template=snow_record_rate_template(state))


def test_evolving_source_keeps_phase_memory_and_history():
    out=jax.jit(advance)()
    assert out.valid
    assert out.source_snow is not None
    assert not out.land.water.snow.remapped
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-4
    memory=out.state.snow_optics
    np.testing.assert_array_equal(memory.active,out.source_snow.topology.state.active)
    np.testing.assert_allclose(memory.temperature,out.source_snow.topology.state.temperature)
    np.testing.assert_allclose(memory.optics.radius,out.source_snow.memory.radius)
    assert memory.active.shape==(5,)
    rates=snow_record_rates(out)
    np.testing.assert_allclose(rates.refreeze_fixed,out.source_snow.refreeze_fixed)


def test_adaptive_source_integrates_only_accepted_physics_and_memory():
    out=jax.jit(lambda s:integrate(s,reject_long=True))(START)
    assert out.valid&out.completed
    assert out.accepted_steps==2
    assert jnp.any(out.trace.used&~out.trace.accepted)
    first=advance(START,60.)
    second=advance(first.state,60.)
    expected=jax.tree.map(lambda a,b:60.*(a+b),snow_record_rates(first),snow_record_rates(second))
    jax.tree.map(lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12),out.integrated_rates,expected)
    np.testing.assert_allclose(out.state.snow_optics.optics.radius,second.state.snow_optics.optics.radius,rtol=1e-12)
    assert abs(out.water_residual)<1e-7 and abs(out.energy_residual)<1e-4


def test_accepted_source_interval_gradient_matches_finite_difference():
    def response(solar):return integrate(solar=solar,attempts=4,reject_long=True).state.land.soil.temperature[0]
    f=jax.jit(response)
    analytic=jax.jit(jax.grad(response))(1.)
    eps=1e-4
    fd=(f(1.+eps)-f(1.-eps))/(2*eps)
    assert jnp.isfinite(analytic)
    np.testing.assert_allclose(analytic,fd,rtol=3e-4,atol=1e-7)


def test_batched_source_interval_normalizes_shared_snow_memory():
    # Shared initial snow/optical arrays with two independent soil columns.
    soil=jax.tree.map(lambda x:jnp.stack((x,x)),START.land.soil)
    state=START._replace(land=START.land._replace(soil=soil))
    out=jax.jit(lambda s:integrate(s,attempts=4))(state)
    assert jnp.all(out.valid)
    assert out.state.snow_optics.optics.radius.shape==(2,5)
    assert out.state.snow_optics.optics.aerosol.shape==(2,5,8)
    assert out.integrated_rates.refreeze_fixed.shape==(2,5)
    np.testing.assert_allclose(out.state.land.soil.temperature[0],out.state.land.soil.temperature[1],rtol=1e-12)
    np.testing.assert_allclose(out.water_residual,0.,atol=1e-7)
    np.testing.assert_allclose(out.energy_residual,0.,atol=1e-4)


def test_cold_snow_free_evolving_path_keeps_empty_optical_layers():
    from gpu_ctsm.state.snow_cover import SnowCoverState
    bare=START._replace(land=START.land._replace(snow=jax.tree.map(jnp.zeros_like,START.land.snow)),
        cover=SnowCoverState(0.,0.,0.,0.),snow_optics=None)
    bare=initialize_evolving_snow(bare,54.)
    out=jax.jit(advance)(bare)
    assert out.valid
    assert jnp.sum(out.state.land.snow.water)==0
    assert not jnp.any(out.state.snow_optics.active)
    assert jnp.all(out.state.snow_optics.optics.radius==0)
    assert out.state.cover.flux_fraction==0
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-4


def test_source_memory_requires_consistent_backend_configuration():
    import pytest
    with pytest.raises(ValueError,match='source_topology_parameters'):
        evolving_land_step(GRID,START,HYDRAULICS,THERMAL,FORCING,INPUT,TRANSFER,physiology,
            ROOTS,-150000.,-500.,60.,INTERCEPTION,AQUIFER,PARAMS,jnp.zeros(3),EMISS)
    with pytest.raises(ValueError,match='EvolvingSnowMemory'):
        advance(START._replace(snow_optics=None))
