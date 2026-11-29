"""Real adaptive physical prefix followed by one record-length groundwater drain."""
from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_groundwater_driver import STATE,PARAMETERS
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology
from test_physical_biogeochemical_record import inputs
from gpu_ctsm.driver.soil_column import explicit_soil_state
from gpu_ctsm.driver.land import land_step,land_enthalpy
from gpu_ctsm.driver.evolving_interval import evolving_interval_step
from gpu_ctsm.driver.deferred_groundwater_record import (DeferredGroundwaterRates,
    deferred_groundwater_proposal,deferred_groundwater_drainage,
    finish_deferred_groundwater_record)
from gpu_ctsm.driver.vegetation_snow_record import SurfaceFluxRecordRates

# Just-below-soil table: the real land step accepts it, recharge crosses the
# table, and baseflow/drainage heat are nonzero.
EDGE=STATE._replace(soil=explicit_soil_state(GRID,HYDRAULICS.porosity,298.,1.),
    aquifer=STATE.aquifer._replace(water_table_depth=1.001))


class VegetationRates(NamedTuple):
    surface_fluxes: object


def initial_state():
    return inputs()[0].day.land._replace(land=EDGE)


def run(attempts=4,vegetation=None):
    initial=initial_state()
    def advance(old,time,dt):
        physical=land_step(GRID,old.land,HYDRAULICS,THERMAL,FORCING,INPUT,TRANSFER,
            physiology,ROOTS,-150000.,-500.,dt,INTERCEPTION,AQUIFER,
            phase_change_model=None,groundwater_parameters=PARAMETERS,
            defer_groundwater_drainage=True)
        physical=physical._replace(valid=physical.valid&(dt<=900.))
        loss=(physical.canopy.energy.exchange.wet_evaporation
            +physical.canopy.energy.exchange.transpiration
            +physical.ground.evaporation+physical.water.runoff)
        return deferred_groundwater_proposal(old._replace(land=physical.state),physical,
            FORCING.rain+FORCING.snow,loss,old.land.aquifer,dt,rates=vegetation)
    storage=lambda s:land_enthalpy(GRID,s.land,HYDRAULICS.porosity,THERMAL)
    template=advance(initial,0.,900.).endpoint
    interval=evolving_interval_step(advance,initial,1800.,storage,minimum_timestep=450.,
        max_attempts=attempts,
        rate_template=DeferredGroundwaterRates(0.,0.,0.,0.,0.,vegetation),
        endpoint_template=template)
    return finish_deferred_groundwater_record(initial,interval,1800.,GRID,
        HYDRAULICS,THERMAL,PARAMETERS)


def test_record_preserves_recharge_heat_and_drains_once():
    initial=initial_state();out=jax.jit(run)()
    assert out.valid and out.interval.accepted_steps>=2
    assert jnp.sum(out.interval.trace.used&~out.interval.trace.accepted)>=1
    assert out.physical.water.source_record.valid
    assert out.physical.water.source_record.duration==1800.
    assert out.physical.water.aquifer.baseflow>0.
    # Accepted integrated recharge mass and advected heat survive the held
    # aquifer and are applied to the charged store exactly once.
    rates=out.interval.integrated_rates
    assert abs(rates.recharge)>0. and abs(rates.exchange_heat)>0.
    prepared=out.physical.water.aquifer.pre_drainage
    np.testing.assert_allclose(prepared.aquifer.water-EDGE.aquifer.water,
        rates.recharge,rtol=0,atol=1e-10)
    np.testing.assert_allclose(prepared.incoming_energy,rates.exchange_heat,
        rtol=0,atol=1e-10)
    # The BGC boundary sees the actual accepted pre-drainage prefix soil.
    jax.tree.map(np.testing.assert_array_equal,
        out.physical.water.pre_drainage.soil,
        out.accepted_endpoint.state.soil)
    assert abs(out.interval.water_residual)<1e-7
    assert abs(out.interval.energy_residual)<1e-4
    assert out.accepted_endpoint.water.aquifer.drainage is None
    assert out.accepted_endpoint.water.aquifer.baseflow==0.
    with pytest.raises(ValueError,match='precede'):
        finish_deferred_groundwater_record(initial,out.interval,1800.,GRID,
            HYDRAULICS,THERMAL,PARAMETERS)
    # Real soil/gas acceptance receives the actual record receipt and state.
    old,record,held,_=inputs()
    old=old._replace(day=old.day._replace(land=old.day.land._replace(land=EDGE)))
    values=out.interval
    packet=record.interval._replace(state=values.state,
        accepted_steps=values.accepted_steps,water_input=values.water_input,
        water_loss=values.water_loss,energy_input=values.energy_input,
        energy_output=values.energy_output)
    record=record._replace(interval=packet)
    held=held._replace(water_stores=held.water_stores._replace(
        aquifer_baseline=jnp.atleast_1d(EDGE.aquifer.water)))
    from test_physical_biogeochemical_record import run as accept
    accepted=jax.jit(accept)(old,record,held,out.physical.water)
    assert accepted.committed and accepted.checkpoint.day.clock.step==1


def test_incomplete_prefix_never_receives_valid_source_commit_receipt():
    out=jax.jit(lambda:run(attempts=2))()
    assert not out.valid and not out.physical.water.source_record.valid


def test_vegetation_qrunoff_receives_deferred_discharge_once():
    plain=jax.jit(run)()
    vegetation=VegetationRates(SurfaceFluxRecordRates(0.,0.,jnp.array(1.)))
    out=jax.jit(lambda:run(vegetation=vegetation))()
    assert out.valid and out.interval.accepted_steps==plain.interval.accepted_steps
    np.testing.assert_allclose(out.physical.water.aquifer.baseflow,
        plain.physical.water.aquifer.baseflow,rtol=0,atol=1e-12)
    discharge=deferred_groundwater_drainage(out.physical.water)
    corrected=out.interval.integrated_rates.vegetation.surface_fluxes.runoff
    np.testing.assert_allclose(corrected,1800.*(1.+discharge),rtol=0,atol=1e-9)
