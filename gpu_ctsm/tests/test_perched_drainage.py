import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.perched_drainage import perched_drainage
from gpu_ctsm.state.soil import SoilState
from test_soil_column import GRID, PARAMS

PARAMETERS=PARAMS._replace(saturated_conductivity=jnp.array([.002,.003,.001,.004]))
STATE=SoilState(jnp.array([282.,280.,278.,268.]),jnp.array([20.,60.,120.,0.]),
                jnp.array([0.,0.,0.,100.]))
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/perched_drainage_reference.json').read_text())


def advance(scalar=1.,slope=15.,depth=.1,state=STATE):
    return perched_drainage(GRID,state,PARAMETERS,.5,depth,slope,scalar,.02,1800.)


@pytest.mark.parametrize('case,scalar,slope,depth',[
    (0,1.,15.,.1),(1,1000.,15.,.1),(2,1.,0.,.1),(3,1.,15.,.5),
    (4,1.,15.,.2),(5,1.,15.,0.)])
def test_compiled_source_parity_and_budgets(case,scalar,slope,depth):
    out=jax.jit(advance)(scalar,slope,depth)
    assert out.valid
    expected=REFERENCE['cases'][case]
    np.testing.assert_allclose(out.state.liquid,expected[:4],rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(out.drainage,expected[4],rtol=1e-13,atol=1e-16)
    np.testing.assert_array_equal(out.state.ice,STATE.ice)
    np.testing.assert_array_equal(out.state.temperature,STATE.temperature)
    assert abs(out.water_residual)<1e-12
    assert abs(out.energy_residual)<1e-6
    np.testing.assert_allclose(out.enthalpy_flux,
        jnp.sum(4188.*out.layer_removal*(STATE.temperature-273.15))/1800.,rtol=1e-14)
    if case==1:
        assert out.drainage<out.requested
        assert out.layer_removal[2]>0.


def test_jit_batch_and_piecewise_gradients():
    batched=jax.jit(advance)(jnp.array([1.,1000.]),15.,.1)
    assert batched.state.liquid.shape==(2,4)
    assert np.all(batched.valid)
    for field in ('drainage','enthalpy_flux'):
        f=lambda depth:getattr(advance(depth=depth),field)
        derivative=jax.jit(jax.grad(f))(.1)
        eps=1e-6
        np.testing.assert_allclose(derivative,(f(.1+eps)-f(.1-eps))/(2*eps),rtol=1e-7,atol=1e-10)


def test_unfunded_and_invalid_inputs_rejected_without_clipping():
    dry=STATE._replace(liquid=STATE.liquid.at[1].set(0.))
    out=advance(state=dry)
    assert not out.valid
    assert out.state.liquid[1]<0.
    assert not advance(slope=-1.).valid
    assert not advance(depth=-.1).valid
    assert not advance(depth=1.1).valid
    assert advance(depth=.6).valid and advance(depth=.6).drainage==0.
    frozen=STATE._replace(temperature=STATE.temperature.at[1].set(273.15))
    assert not advance(state=frozen).valid


def test_coupled_land_perched_runoff_and_heat_budget():
    from gpu_ctsm.biogeophys.phase_change import supercooled_liquid
    from gpu_ctsm.biogeophys.perched_drainage import PerchedDrainageParameters
    from gpu_ctsm.driver.land import land_step
    from test_land import INPUT, FORCING, TRANSFER, physiology
    from test_water_cycle import INITIAL, HYDRAULICS, THERMAL, ROOTS, INTERCEPTION, AQUIFER
    t=jnp.array([280.,280.,268.,278.])
    total=jnp.array([.5,.94,.95,.65])*.45*GRID.thickness*jnp.array([1000.,1000.,917.,1000.])
    liquid=supercooled_liquid(t,total,.45,GRID.thickness,120.,4.)
    state=INITIAL._replace(soil=SoilState(t,liquid,total-liquid))
    def run(scalar):
        return land_step(GRID,state,HYDRAULICS,THERMAL,
            FORCING._replace(rain=0.,air_temperature=280.,ground_shortwave=20.),
            INPUT._replace(air_temperature=280.,air_humidity=.005,absorbed_shortwave=50.,incoming_longwave=300.),
            TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
            phase_change_model='clapp_hornberger',
            perched_parameters=PerchedDrainageParameters(15.,scalar,.02))
    out=jax.jit(run)(1.)
    assert out.valid
    assert out.water.perched.drainage>0.
    np.testing.assert_allclose(out.water.runoff,
        out.water.surface.runoff+out.water.perched.drainage,atol=1e-14)
    assert abs(out.water.water_residual)<1e-8
    assert abs(out.energy_residual)<1e-4
    np.testing.assert_allclose(out.water.soil.state.liquid-out.state.soil.liquid,
        out.water.perched.layer_removal,atol=1e-13)
