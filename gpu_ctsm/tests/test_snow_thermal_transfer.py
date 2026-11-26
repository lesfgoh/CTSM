import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.snow_topology import SnowTopologyState
from gpu_ctsm.biogeophys.phase_change import enthalpy
from gpu_ctsm.driver.snow_topology import SnowTopologyParameters,update_snow_topology
from gpu_ctsm.driver.snow_thermal_transfer import apply_snow_topology
from gpu_ctsm.state.hydrology import SnowLayers
from test_water_cycle import INITIAL

ROOT=Path(__file__).parents[1]
CASES=json.loads((ROOT/'fixtures/snow_removal_reference.json').read_text())['cases']
PARAMETERS=SnowTopologyParameters(jnp.array([.01,.02,.05,.1,.2]),
    jnp.array([.03,.1,.2,.5,1.]),jnp.array([.02,.05,.1,.3,1.]),54.)


def initial(case,soil_temperature=268.,soil_water=10.):
    state=SnowTopologyState(**{k:jnp.asarray(v) for k,v in case['state'].items()})
    land=INITIAL._replace(snow=SnowLayers(state.liquid+state.ice,enthalpy(state.temperature,state.liquid,state.ice),state.depth),
        soil=INITIAL.soil._replace(temperature=INITIAL.soil.temperature.at[0].set(soil_temperature),
            liquid=INITIAL.soil.liquid.at[0].set(soil_water),ice=INITIAL.soil.ice.at[0].set(0.)))
    return state,land


def apply(state,land):
    topology=update_snow_topology(state,PARAMETERS)
    return topology,apply_snow_topology(land,topology,100000.,.45,.05,120.,4.)


@pytest.mark.parametrize('index,temperature,water',[(0,268.,10.),(2,280.,10.),
    (3,268.,22.5),(4,268.,10.),(4,280.,10.),(5,268.,10.),(6,268.,10.),(11,268.,10.),(12,268.,10.)])
def test_topology_receipts_close_thermal_land_stores(index,temperature,water):
    state,land=initial(CASES[index],temperature,water)
    topology,out=jax.jit(apply)(state,land)
    assert out.valid
    assert abs(out.water_residual)<1e-8
    assert abs(out.energy_residual)<1e-5
    assert out.source_energy_change==topology.removal.internal_energy_change
    assert out.state.surface.water>=land.surface.water
    if index==4 and temperature==268.:assert out.unresolved_snow
    if index==4 and temperature==280.:assert not out.unresolved_snow and out.surface_water>0
    if index==3:
        assert out.surface_water>0
        assert abs(out.energy_residual)<1e-7  # near-liquidus precision regression


def test_thermal_transfer_temperature_gradient_and_wrong_origin_rejection():
    state,land=initial(CASES[4],268.,10.)
    def response(temperature):
        modified=land._replace(soil=land.soil._replace(temperature=land.soil.temperature.at[0].set(temperature)))
        return apply(state,modified)[1].state.soil.temperature[0]
    analytic=jax.jit(jax.grad(response))(268.)
    f=jax.jit(response);eps=1e-4
    fd=(f(268.+eps)-f(268.-eps))/(2*eps)
    np.testing.assert_allclose(analytic,fd,rtol=2e-6,atol=1e-8)
    proposal=update_snow_topology(state,PARAMETERS)
    wrong=land._replace(snow=land.snow._replace(water=land.snow.water.at[0].add(1.)))
    assert not apply_snow_topology(wrong,proposal,100000.,.45,.05,120.,4.).valid


def test_batched_receipt_application_preserves_each_column():
    state,land=initial(CASES[4],268.,10.)
    batched_state=jax.tree.map(lambda x:jnp.stack((x,x)),state)
    batched_land=jax.tree.map(lambda x:jnp.stack((x,x)),land)
    batched_land=batched_land._replace(soil=batched_land.soil._replace(
        temperature=batched_land.soil.temperature.at[1,0].set(280.)))
    topology,out=jax.jit(jax.vmap(apply))(batched_state,batched_land)
    assert jnp.all(out.valid)
    np.testing.assert_array_equal(out.unresolved_snow,[True,False])
    np.testing.assert_allclose(out.water_residual,0.,atol=1e-8)
    np.testing.assert_allclose(out.energy_residual,0.,atol=1e-5)
