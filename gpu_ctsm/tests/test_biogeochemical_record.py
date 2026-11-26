"""Controlled record packets check one selection of physics/clock/soil/gas."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_soil_methane import setup as bio_setup
from test_clocked_carbon_day import Clock,Interval,Record,packet
from gpu_ctsm.state.soil import SoilState
from gpu_ctsm.state.hydrology import WaterCycleState,CanopyWater,SurfaceWater,SnowLayers,AquiferState
from gpu_ctsm.state.snow_cover import SnowCoverState
from gpu_ctsm.state.evolving_land import EvolvingLandState
from gpu_ctsm.state.carbon import CohortCarbonRates
from gpu_ctsm.driver.clocked_carbon_day import initialize_clocked_carbon_day
from gpu_ctsm.biogeochem.organic_transport import OrganicMixingParameters
from gpu_ctsm.driver.biogeochemical_record import (BiogeochemicalRecordCheckpoint,SoilMethaneRecordInputs,accept_biogeochemical_record)
from test_soil_methane import R


def setup():
    bio,rf,sp,grid,drainage,gf,gp,stores=bio_setup()
    water=WaterCycleState(SoilState(jnp.concatenate((gf.soil.temperature,jnp.array([300.]))),stores.soil_liquid[0],stores.soil_ice[0]),
        CanopyWater(stores.canopy_liquid[0],stores.canopy_snow[0]),SurfaceWater(stores.surface_water[0],jnp.array(0.)),
        SnowLayers(jnp.zeros(2),jnp.zeros(2),jnp.zeros(2)),AquiferState(stores.aquifer[0],jnp.array(5.),jnp.array(300.)))
    land=EvolvingLandState(water,SnowCoverState(*(jnp.array(0.) for _ in range(4))),jnp.array(0.))
    day=initialize_clocked_carbon_day(land,Clock(jnp.array(0)),CohortCarbonRates(*(jnp.zeros(2) for _ in range(3))))
    rates=packet().interval.integrated_rates
    record=Record(Interval(land,1800.,0.,0.,0.,0.,1,True,True,rates),Clock(jnp.array(1)),True)
    inputs=SoilMethaneRecordInputs(rf,sp,grid,OrganicMixingParameters(1e-7,3e-7,2.),5.,4.,3,drainage,.4,gf,gp,stores,
        jnp.ones(1),0.,1.,0,.9,R['slope'],R['intercept'],0.,.002,9.,30.*86400.,2.,10.*86400.)
    return BiogeochemicalRecordCheckpoint(day,bio),record,inputs


def test_record_clock_carbon_soil_and_gas_commit_once():
    old,record,inputs=setup()
    out=jax.jit(lambda c:accept_biogeochemical_record(c,record,inputs,supplemental_nitrogen=True))(old)
    assert out.committed and out.checkpoint.day.clock.step==1
    assert out.checkpoint.day.ledger.records==1 and out.checkpoint.day.ledger.elapsed==1800.
    assert jnp.any(out.checkpoint.biogeochemistry.soil.pools.carbon!=old.biogeochemistry.soil.pools.carbon)
    assert not out.checkpoint.biogeochemistry.gas.gas.column.inundation.first_step
    duplicate=accept_biogeochemical_record(out.checkpoint,record,inputs,supplemental_nitrogen=True)
    assert not duplicate.committed and duplicate.checkpoint.day.failed
    jax.tree.map(np.testing.assert_array_equal,duplicate.checkpoint.biogeochemistry,out.checkpoint.biogeochemistry)
    np.testing.assert_array_equal(duplicate.checkpoint.day.carbon,out.checkpoint.day.carbon)


@pytest.mark.parametrize('failure',['physical','soil','gas','endpoint'])
def test_every_failure_restores_stores_clock_and_buffers_and_stops_day(failure):
    old,record,inputs=setup()
    if failure=='physical':record=record._replace(committed=False)
    if failure=='soil':inputs=inputs._replace(reaction_forcing=inputs.reaction_forcing._replace(ammonium_import=-jnp.ones(3)))
    if failure=='gas':inputs=inputs._replace(gas_forcing=inputs.gas_forcing._replace(atmosphere=jnp.array([jnp.nan,8.6])))
    if failure=='endpoint':
        s=record.interval.state;land=s.land._replace(soil=s.land.soil._replace(temperature=s.land.soil.temperature.at[0].add(1.)))
        record=record._replace(interval=record.interval._replace(state=s._replace(land=land)))
    out=accept_biogeochemical_record(old,record,inputs,supplemental_nitrogen=True)
    assert not out.committed and out.checkpoint.day.failed
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint.biogeochemistry,old.biogeochemistry)
    for field in ['land','clock','carbon','ledger']:
        jax.tree.map(np.testing.assert_array_equal,getattr(out.checkpoint.day,field),getattr(old.day,field))
