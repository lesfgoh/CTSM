import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.soil_grid import grid_from_interfaces
from gpu_ctsm.biogeophys.soil_domain import BedrockParameters,hydrologic_grid
from gpu_ctsm.biogeophys.soil_hydraulics import root_profile
from gpu_ctsm.biogeophys.soil_thermal import thermal_properties
from gpu_ctsm.driver.soil_column import explicit_soil_state,soil_column_step
from gpu_ctsm.driver.land import land_step
from test_soil_column import PARAMS,THERMAL,BOUNDARY
from test_land import INPUT,TRANSFER,physiology,FORCING
from test_water_cycle import INITIAL,INTERCEPTION,AQUIFER

GRID=grid_from_interfaces([0.,.05,.2,.5,1.,2.,4.])
HG=hydrologic_grid(GRID,4)
ROOTS=root_profile(HG.interfaces,7.,1.)
STATE=explicit_soil_state(GRID,PARAMS.porosity,jnp.array([298.,298.,298.,298.,290.,285.]),.65,hydrologic_layers=4)


def advance(state=STATE,rock=BedrockParameters(),phase=None,bottom=None):
    return soil_column_step(GRID,state,PARAMS,THERMAL,BOUNDARY,ROOTS,-150000.,-500.,1800.,
        hydrologic_layers=4,bedrock=rock,phase_change_model=phase,bottom=bottom)


def test_bedrock_storage_conduction_and_separate_water_bottom():
    ref=json.loads((Path(__file__).parents[1]/'fixtures/subsurface_reference.json').read_text())
    np.testing.assert_allclose([BedrockParameters().conductivity,BedrockParameters().heat_capacity],ref['bedrock'])
    props=thermal_properties(GRID,STATE.temperature,STATE.liquid,STATE.ice,PARAMS.porosity,THERMAL,hydrologic_layers=4)
    assert props.valid
    np.testing.assert_allclose(props.heat_capacity[-2:],2e6*GRID.thickness[-2:])
    np.testing.assert_allclose(props.conductivity[-2:],3.)
    out=jax.jit(advance)()
    assert out.valid
    assert out.state.temperature[-2]>STATE.temperature[-2]
    assert out.water.interface_flux.shape==(5,) and out.heat.interface_flux.shape==(7,)
    np.testing.assert_array_equal(out.state.liquid[-2:],0.)
    assert out.water.interface_flux[-1]==0.
    assert abs(out.energy_residual)<1e-5
    assert abs(out.water.water_residual)<1e-8
    # An explicit draining boundary exports heat to the aquifer, not into rock.
    drain=jax.jit(lambda:advance(bottom='free_drainage'))()
    assert drain.valid and drain.water.interface_flux[-1]>0.
    assert abs(drain.energy_residual)<1e-5
    invalid=advance(STATE._replace(liquid=STATE.liquid.at[-1].set(.1)))
    assert not invalid.valid
    assert not advance(rock=BedrockParameters(-1.,3.)).valid
    with_roots_in_rock=jnp.concatenate((ROOTS,jnp.array([.01,0.])))
    assert not soil_column_step(GRID,STATE,PARAMS,THERMAL,BOUNDARY,with_roots_in_rock,-150000.,-500.,1800.,hydrologic_layers=4).valid


def test_cold_dry_bedrock_no_water_and_implicit_gradient():
    cold=STATE._replace(temperature=jnp.array([278.,278.,278.,276.,270.,260.]))
    out=jax.jit(lambda s:advance(s,phase='clapp_hornberger'))(cold)
    assert out.valid
    assert out.state.temperature[-1]<273.15
    np.testing.assert_array_equal(out.state.liquid[-2:]+out.state.ice[-2:],0.)
    assert abs(out.energy_residual)<1e-5
    f=jax.jit(lambda k:advance(rock=BedrockParameters(2e6,k)).state.temperature[3])
    grad=jax.jit(jax.grad(f))(3.);eps=.001
    np.testing.assert_allclose(grad,(f(3.+eps)-f(3.-eps))/(2*eps),rtol=1e-5,atol=1e-8)
    batch=jax.tree.map(lambda x:jnp.stack((x,x)),STATE)
    assert np.all(jax.jit(advance)(batch).valid)


def test_coupled_land_bedrock_whole_mass_energy_and_gradient():
    state=INITIAL._replace(soil=STATE)
    def run(s,k=3.):
        return land_step(GRID,s,PARAMS,THERMAL,FORCING,INPUT,TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,
            INTERCEPTION,AQUIFER,phase_change_model=None,hydrologic_layers=4,bedrock=BedrockParameters(2e6,k),equilibrium_flow=True)
    out=jax.jit(run)(state)
    assert out.valid
    assert abs(out.energy_residual)<1e-4 and abs(out.water.water_residual)<1e-8
    np.testing.assert_array_equal(out.state.soil.liquid[-2:],0.)
    assert out.water.soil.water.interface_flux[-1]==0.
    loss=jax.jit(lambda k:run(state,k).state.soil.temperature[3])
    grad=jax.jit(jax.grad(loss))(3.);eps=.001
    np.testing.assert_allclose(grad,(loss(3.+eps)-loss(3.-eps))/(2*eps),rtol=1e-5,atol=1e-8)
