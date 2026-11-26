"""Both gas zones commit together, with native conductance/history handoff."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_methane_zone import setup as zone_setup
from gpu_ctsm.biogeochem.methane_inundation import MethaneInundationMemory
from gpu_ctsm.biogeochem.methane_surface import SurfaceGasState
from gpu_ctsm.driver.methane_column import MethaneColumnState,methane_column_step


def setup():
    dry,f,p=zone_setup()
    wet=dry._replace(methane=dry.methane*2.,oxygen=dry.oxygen*2.,
        surface=SurfaceGasState(jnp.array(.1),jnp.array(.2),jnp.array(.01)))
    return MethaneColumnState(dry,wet,MethaneInundationMemory(jnp.array(.2),jnp.array(.2),jnp.array(.1),jnp.array(.001),jnp.array(False))),f,p


def run(state,f,p,fraction=.4,snow_depth=0.):
    return methane_column_step(state,f,p,1,1800.,fraction,snow_depth,.002,9.,30.*86400.,2.,10.*86400.)


@pytest.mark.parametrize('fraction',[0.,.4,1.])
def test_two_zone_updates_area_weighted_journals_and_history(fraction):
    state,f,p=setup();out=jax.jit(lambda s:run(s,f,p,fraction))(state)
    assert out.committed
    assert abs(out.methane_residual)<1e-10 and abs(out.oxygen_residual)<1e-10
    assert abs(out.native_carbon_residual)<1e-7
    assert not out.state.inundation.first_step
    np.testing.assert_array_equal(out.state.unsaturated.layer_redox,out.state.saturated.layer_redox)
    np.testing.assert_allclose(out.methane_flux_kg_carbon,out.methane_flux*12.011/1000.,rtol=1e-14)


def test_snow_conductance_is_handed_off_before_saturated_call():
    state,f,p=setup();f=f._replace(snow=f.snow._replace(active=jnp.array([True,True])))
    out=run(state,f,p,snow_depth=.1)
    assert out.committed
    assert out.saturated.ground_conductance<out.unsaturated.ground_conductance<f.ground_conductance
    np.testing.assert_allclose(1./out.saturated.ground_conductance,
        2./out.unsaturated.ground_conductance-1./f.ground_conductance,rtol=1e-12)
    assert out.state.inundation.fraction==state.inundation.pre_snow


def test_failed_second_zone_restores_both_zones_and_every_memory_field():
    state,f,p=setup();state=state._replace(saturated=state.saturated._replace(oxygen=state.saturated.oxygen.at[0].set(jnp.nan)))
    out=run(state,f,p)
    assert out.unsaturated.committed and not out.saturated.committed and not out.committed
    jax.tree.map(np.testing.assert_array_equal,out.state,state)


def test_inundation_gradient_through_both_zone_solves_and_first_step_receipt():
    state,f,p=setup()
    objective=lambda fraction:run(state,f,p,fraction).methane_flux
    derivative=jax.jit(jax.grad(objective))(.4);eps=1e-4
    np.testing.assert_allclose(derivative,(objective(.4+eps)-objective(.4-eps))/(2*eps),rtol=2e-6,atol=1e-9)
    first=state._replace(inundation=state.inundation._replace(first_step=jnp.array(True)))
    out=run(first,f,p)
    assert out.committed and out.mixing.methane_change!=0. and abs(out.methane_residual)<1e-10
    assert not out.state.inundation.first_step
