import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import pytest
from gpu_ctsm.driver.evolving_interval import evolving_interval_step,interval_proposal,SNOW_COLLAPSES
from gpu_ctsm.driver.evolving_land import evolving_land_step
from gpu_ctsm.driver.land import land_enthalpy
from gpu_ctsm.state.hydrology import SnowLayers
from test_unresolved_exchange import thin_state
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology
from test_evolving_land import PARAMS,EMISS


@pytest.mark.parametrize('layered',[False,True])
def test_coupled_collapse_substeps_close_independent_interval_ledgers(layered):
    forcing=FORCING._replace(rain=0.,air_temperature=268.,ground_shortwave=0.)
    inputs=INPUT._replace(air_temperature=268.,air_humidity=.001,incoming_longwave=240.,absorbed_shortwave=0.)
    def advance(state,elapsed,dt):
        out=evolving_land_step(GRID,state,HYDRAULICS,THERMAL,forcing,inputs,TRANSFER,
            physiology,ROOTS,-150000.,-500.,dt,INTERCEPTION,AQUIFER,PARAMS,jnp.zeros(3),EMISS,
            phase_change_model='clapp_hornberger',pond_freezing=True)
        return interval_proposal(out,forcing)
    energy=lambda s:land_enthalpy(GRID,s.land,.45,THERMAL)
    state=thin_state()._replace(unresolved_snow=False)
    if layered:
        snow=SnowLayers(*(jnp.array([v,0.,0.]) for v in state.land.snow))
        state=state._replace(land=state.land._replace(snow=snow))
    out=jax.jit(lambda s:evolving_interval_step(advance,s,1800.,energy,
        minimum_timestep=60.,max_attempts=24))(state)
    assert out.valid and out.completed and out.accepted_steps>1
    assert out.state.unresolved_snow and jnp.sum(out.state.land.snow.water)>0.
    assert abs(out.water_residual)<1e-7 and abs(out.energy_residual)<1e-4
    event=out.trace.accepted&((out.trace.event&SNOW_COLLAPSES)!=0)
    assert event.sum()==1
    assert jnp.all(jnp.where(event,out.trace.timestep,0.)<=60.)
