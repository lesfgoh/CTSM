"""Real adaptive physical prefix followed by a single source-length drain."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_groundwater_driver import STATE
from test_non_aquifer_drainage import P,PP
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology
from test_physical_biogeochemical_record import inputs
from gpu_ctsm.driver.land import land_step,land_enthalpy
from gpu_ctsm.driver.evolving_interval import evolving_interval_step
from gpu_ctsm.driver.deferred_non_aquifer_record import (DeferredRecordRates,
    deferred_non_aquifer_proposal,finish_deferred_non_aquifer_record)


def run(scalar=.001,attempts=4):
    initial=inputs()[0].day.land._replace(land=STATE)
    parameters=P._replace(baseflow_scalar=scalar)
    def advance(old,time,dt):
        physical=land_step(GRID,old.land,HYDRAULICS,THERMAL,FORCING,
            INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,dt,INTERCEPTION,AQUIFER,
            non_aquifer_parameters=parameters,perched_parameters=PP,phase_change_model=None,
            defer_non_aquifer_drainage=True)
        physical=physical._replace(valid=physical.valid&(dt<=900.))
        loss=(physical.canopy.energy.exchange.wet_evaporation+physical.canopy.energy.exchange.transpiration
            +physical.ground.evaporation+physical.water.runoff)
        return deferred_non_aquifer_proposal(old._replace(land=physical.state),physical,
            FORCING.rain+FORCING.snow,loss,STATE.aquifer.water_table_depth)
    storage=lambda s:land_enthalpy(GRID,s.land,HYDRAULICS.porosity,THERMAL)
    template=advance(initial,0.,900.).endpoint
    interval=evolving_interval_step(advance,initial,1800.,storage,minimum_timestep=450.,
        max_attempts=attempts,rate_template=DeferredRecordRates(0.,0.),endpoint_template=template)
    return finish_deferred_non_aquifer_record(initial,interval,1800.,GRID,HYDRAULICS,THERMAL,parameters,PP)


def test_two_physical_steps_one_drainage_and_source_record_receipt():
    out=jax.jit(run)()
    assert out.valid and out.interval.accepted_steps==2
    assert jnp.sum(out.interval.trace.used&~out.interval.trace.accepted)>=1
    assert out.physical.water.source_record.valid
    assert out.physical.water.source_record.duration==1800.
    assert out.physical.water.aquifer.baseflow>0.
    assert abs(out.interval.water_residual)<1e-7 and abs(out.interval.energy_residual)<1e-4
    assert out.accepted_endpoint.water.aquifer.drainage is None
    assert out.accepted_endpoint.water.aquifer.baseflow==0.
    with pytest.raises(ValueError,match='precede'):
        finish_deferred_non_aquifer_record(inputs()[0].day.land,out.interval,1800.,GRID,HYDRAULICS,THERMAL,P,PP)
    # Final drainage uses full source dt, never the accepted 900-second trial.
    np.testing.assert_allclose(out.physical.water.non_aquifer.lateral.physical_drainage*1800.,
        jnp.sum(out.physical.water.non_aquifer.lateral.layer_removal),atol=1e-10)
    # Physical and drainage receipts are real; clock/carbon/SW packet inputs
    # remain controlled until the environmental host supplies their producers.
    from test_physical_biogeochemical_record import run as accept
    old,record,held,_=inputs()
    old=old._replace(day=old.day._replace(land=old.day.land._replace(land=STATE)))
    values=out.interval
    packet=record.interval._replace(state=values.state,accepted_steps=values.accepted_steps,
        water_input=values.water_input,water_loss=values.water_loss,
        energy_input=values.energy_input,energy_output=values.energy_output)
    record=record._replace(interval=packet)
    held=held._replace(water_stores=held.water_stores._replace(aquifer_baseline=jnp.atleast_1d(STATE.aquifer.water)))
    accepted=jax.jit(accept)(old,record,held,out.physical.water)
    assert accepted.committed and accepted.checkpoint.day.clock.step==1


def test_incomplete_prefix_never_receives_valid_source_commit_receipt():
    out=jax.jit(lambda:run(attempts=2))()
    assert not out.valid and not out.physical.water.source_record.valid


def test_gradient_through_accepted_endpoint_and_one_record_drain():
    f=jax.jit(lambda scalar:jnp.sum(run(scalar).physical.state.soil.liquid*jnp.arange(1.,5.)))
    eps=1e-6
    ad=jax.jit(jax.grad(f))(.001)
    assert jnp.isfinite(ad) and ad!=0.
    np.testing.assert_allclose(ad,(f(.001+eps)-f(.001-eps))/(2*eps),rtol=1e-5,atol=1e-7)
