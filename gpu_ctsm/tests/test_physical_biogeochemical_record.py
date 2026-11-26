"""Real physical step plus controlled clock/carbon packet selects whole state."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_biogeochemical_record import setup
from test_groundwater_driver import advance,STATE
from test_water_cycle import GRID,HYDRAULICS
from gpu_ctsm.driver.physical_biogeochemical_record import accept_physical_biogeochemical_record


def inputs():
    old,record,held=setup();water=advance()
    old=old._replace(day=old.day._replace(land=old.day.land._replace(land=STATE)))
    end=record.interval.state._replace(land=water.state)
    record=record._replace(interval=record.interval._replace(state=end))
    return old,record,held,water


def run(old,record,held,water,dt=1800.):
    return accept_physical_biogeochemical_record(old,record,held,water,GRID,HYDRAULICS,
        physical_timestep=dt,ground_temperature=water.state.soil.temperature[0],supplemental_nitrogen=True)


def test_actual_water_snapshot_drives_atomic_soil_gas_and_clock():
    old,record,held,water=inputs();out=jax.jit(run)(old,record,held,water)
    assert out.committed and out.checkpoint.day.clock.step==1
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint.day.land.land,water.state)
    assert jnp.any(out.checkpoint.biogeochemistry.soil.pools.carbon!=old.biogeochemistry.soil.pools.carbon)
    # Synthetic physical fields in templates are overwritten; held plant
    # boundaries remain required independently of physical state mapping.
    changed=held._replace(gas_forcing=held.gas_forcing._replace(
        soil=held.gas_forcing.soil._replace(liquid=jnp.full_like(held.gas_forcing.soil.liquid,1e6))))
    again=jax.jit(run)(old,record,changed,water)
    jax.tree.map(np.testing.assert_array_equal,again.checkpoint.biogeochemistry,out.checkpoint.biogeochemistry)


@pytest.mark.parametrize('failure',['adaptive','duration','physical','endpoint'])
def test_no_partial_history_on_incomplete_or_incoherent_physical_record(failure):
    old,record,held,water=inputs();dt=1800.
    if failure=='adaptive':record=record._replace(interval=record.interval._replace(accepted_steps=2))
    if failure=='duration':dt=900.
    if failure=='physical':water=water._replace(valid=False)
    if failure=='endpoint':
        e=record.interval.state
        e=e._replace(land=e.land._replace(soil=e.land.soil._replace(liquid=e.land.soil.liquid.at[0].add(1.))))
        record=record._replace(interval=record.interval._replace(state=e))
    out=run(old,record,held,water,dt)
    assert not out.committed and out.checkpoint.day.failed
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint.biogeochemistry,old.biogeochemistry)
    for field in ['land','clock','carbon','ledger']:
        jax.tree.map(np.testing.assert_array_equal,getattr(out.checkpoint.day,field),getattr(old.day,field))


def test_accepted_plant_water_integrals_replace_held_transpiration_and_effective_roots():
    from gpu_ctsm.driver.vegetation_snow_record import PlantWaterRecordRates
    old,record,held,water=inputs()
    patches=jax.tree.map(lambda x:x[:1],held.gas_forcing.patches)._replace(weight=jnp.ones(1))
    held=held._replace(gas_forcing=held.gas_forcing._replace(patches=patches))
    rates=record.interval.integrated_rates._replace(plant_water=PlantWaterRecordRates(
        jnp.array(.6),jnp.array([.1,.2,.3])))
    record=record._replace(interval=record.interval._replace(integrated_rates=rates))
    advance=jax.jit(run)
    out=advance(old,record,held,water)
    assert out.committed
    changed=held._replace(gas_forcing=held.gas_forcing._replace(patches=patches._replace(
        transpiration=jnp.full(1,100.),effective_roots=jnp.zeros((1,3)))))
    again=advance(old,record,changed,water)
    assert again.committed
    jax.tree.map(np.testing.assert_array_equal,again.checkpoint,out.checkpoint)
    bad=record._replace(interval=record.interval._replace(integrated_rates=rates._replace(
        plant_water=rates.plant_water._replace(transpiration=jnp.array(.7)))))
    rejected=advance(old,bad,held,water)
    assert not rejected.committed
    jax.tree.map(np.testing.assert_array_equal,rejected.checkpoint.biogeochemistry,old.biogeochemistry)
