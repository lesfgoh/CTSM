"""Controller ledgers, event brackets and rejected-step differentiation."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.driver.evolving_interval import (evolving_interval_step,IntervalProposal,transition_events,
    SNOW_DISAPPEARS,POND_APPEARS,SNOW_RESOLVES,SNOW_AREA_DISAPPEARS)
from gpu_ctsm.state.evolving_land import EvolvingLandState
from gpu_ctsm.state.hydrology import SnowState,SurfaceWater
from gpu_ctsm.state.snow_cover import SnowCoverState
from test_water_cycle import INITIAL


def initial(snow=1.):
    return EvolvingLandState(INITIAL._replace(snow=SnowState(snow,-333700.*snow,snow/200.),
        surface=SurfaceWater(0.,0.)),SnowCoverState(.2,.2,snow/.2/200.,snow),0.,True)


def storage(s):return s.land.snow.enthalpy+s.land.surface.enthalpy


def melt(heat=1000.,maximum=1e9):
    def advance(s,time,dt):
        energy=s.land.snow.enthalpy+s.land.surface.enthalpy+dt*heat
        ice=jnp.maximum(-energy/333700.,0.)
        melted=s.land.snow.water-ice
        pond=s.land.surface.water+melted
        snow=SnowState(ice,-333700.*ice,ice/200.)
        land=s.land._replace(snow=snow,surface=SurfaceWater(pond,jnp.maximum(energy,0.)))
        cover=SnowCoverState(jnp.where(ice>0.,.2,0.),jnp.where(ice>0.,.2,0.),
            ice/200./.2,jnp.where(ice>0.,s.cover.integrated_snow,0.))
        new=EvolvingLandState(land,cover,0.,ice>0.)
        return IntervalProposal(new,0.,0.,heat,0.,dt<=maximum)
    return advance


def test_melt_event_is_localized_and_rejected_trials_do_not_count():
    out=jax.jit(lambda s:evolving_interval_step(melt(),s,1800.,storage,
        minimum_timestep=.5,max_attempts=80))(initial())
    assert out.valid and out.completed and not out.failed and not out.exhausted
    assert out.state.land.snow.water==0. and out.state.land.surface.water==1.
    np.testing.assert_allclose(out.state.land.surface.enthalpy,1800000.-333700.,atol=1e-7)
    np.testing.assert_allclose(out.energy_input,1800000.,atol=1e-7)
    assert abs(out.energy_residual)<1e-7 and abs(out.water_residual)<1e-8
    event=out.trace.accepted&((out.trace.event&SNOW_DISAPPEARS)!=0)
    assert event.sum()==1
    start=out.trace.elapsed[event][0];dt=out.trace.timestep[event][0]
    assert start<=333.7<=start+dt and dt<=.5
    assert jnp.any(out.trace.used&~out.trace.accepted)


def test_invalid_long_proposals_are_retried_and_capacity_failure_is_explicit():
    # No transition within this interval; only the stability limit controls dt.
    state=initial()
    state=state._replace(land=state.land._replace(surface=SurfaceWater(.1,0.)))
    out=jax.jit(lambda s:evolving_interval_step(melt(heat=10.,maximum=450.),s,
        1800.,storage,max_attempts=16))(state)
    assert out.valid and out.accepted_steps==4
    assert jnp.any(out.trace.used&~out.trace.proposal_valid)
    failed=evolving_interval_step(melt(maximum=0.),initial(),1800.,storage,
        minimum_timestep=900.,max_attempts=4)
    assert not failed.valid and failed.failed and not failed.exhausted
    assert failed.elapsed==0. and failed.energy_input==0.
    exhausted=evolving_interval_step(melt(),initial(),1800.,storage,max_attempts=1)
    assert not exhausted.valid and exhausted.exhausted and not exhausted.failed
    assert exhausted.elapsed==0. and exhausted.energy_input==0.


def test_outer_ledgers_reject_a_falsely_valid_proposal():
    def bad(s,time,dt):
        good=melt(10.)(s,time,dt)
        return good._replace(energy_input=0.)
    out=evolving_interval_step(bad,initial(),1800.,storage,minimum_timestep=900.,max_attempts=4)
    assert out.failed and not out.valid and out.elapsed==0.


def test_shared_batch_grid_localizes_first_and_second_melt_events():
    batch=jax.tree.map(lambda a,b:jnp.stack((jnp.asarray(a),jnp.asarray(b))),initial(1.),initial(2.))
    out=jax.jit(lambda s:evolving_interval_step(melt(),s,1800.,storage,
        minimum_timestep=1.,max_attempts=100))(batch)
    assert jnp.all(out.valid) and out.completed
    np.testing.assert_allclose(out.state.land.surface.water,[1.,2.],atol=1e-10)
    np.testing.assert_allclose(out.energy_input,[1800000.,1800000.],atol=1e-7)
    assert jnp.all(out.event_steps>0) and out.trace.event.shape==(100,2)


def test_conditional_gradient_through_melt_and_rejected_trials():
    def response(heat):
        return evolving_interval_step(melt(heat,maximum=600.),initial(),1800.,storage,
            minimum_timestep=1.,max_attempts=80).state.land.surface.enthalpy
    gradient=jax.jit(jax.grad(response))(1000.)
    np.testing.assert_allclose(gradient,1800.,rtol=1e-12)
    eps=.001
    np.testing.assert_allclose(gradient,(response(1000.+eps)-response(1000.-eps))/(2.*eps),rtol=1e-7)


def test_rejected_nan_proposal_does_not_poison_accepted_gradient():
    def response(heat):
        def advance(s,time,dt):
            p=melt(heat,maximum=600.)(s,time,dt)
            factor=jnp.sqrt(jnp.where(dt>600.,-1.,1.))
            land=p.state.land._replace(surface=p.state.land.surface._replace(
                enthalpy=p.state.land.surface.enthalpy*factor))
            return p._replace(state=p.state._replace(land=land))
        return evolving_interval_step(advance,initial(),1800.,storage,
            minimum_timestep=1.,max_attempts=80).state.land.surface.enthalpy
    np.testing.assert_allclose(jax.jit(jax.grad(response))(1000.),1800.,rtol=1e-12)


def test_callback_clock_integrates_varying_forcing_on_the_accepted_grid():
    state=initial()
    state=state._replace(land=state.land._replace(surface=SurfaceWater(.1,0.)))
    def advance(s,time,dt):return melt(.001*(time+.5*dt))(s,time,dt)
    out=jax.jit(lambda s:evolving_interval_step(advance,s,1800.,storage,
        maximum_timestep=300.,max_attempts=8))(state)
    assert out.valid and out.accepted_steps==6
    np.testing.assert_allclose(out.energy_input,.001*1800.**2/2.,atol=1e-9)
    np.testing.assert_array_equal(out.trace.elapsed[out.trace.accepted],jnp.arange(6)*300.)


def test_batched_representation_area_and_compound_event_flags():
    old=initial()
    gone=initial(0.)._replace(land=initial(0.).land._replace(surface=SurfaceWater(1.,0.)))
    states=[old._replace(unresolved_snow=False),old._replace(cover=old.cover._replace(flux_fraction=0.)),gone]
    batch=jax.tree.map(lambda *values:jnp.stack(tuple(jnp.asarray(x) for x in values)),*states)
    result=jax.jit(transition_events)(old,batch)
    np.testing.assert_array_equal(result,[SNOW_RESOLVES,SNOW_AREA_DISAPPEARS,SNOW_DISAPPEARS|POND_APPEARS])
