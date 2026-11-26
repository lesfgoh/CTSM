"""Physical endpoints retain every store in source diagnostic conversion."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_water_cycle import INITIAL,BOUNDARY,advance
from gpu_ctsm.driver.water_cycle import total_water
from gpu_ctsm.driver.water_storage_boundary import physical_water_storage
from gpu_ctsm.biogeophys.water_storage import soil_column_water_storage
from gpu_ctsm.state.hydrology import SnowLayers


def mapped(state,unresolved=False):
    state=jax.tree.map(lambda x:jnp.asarray(x)[None,...],state)
    return physical_water_storage(state,plant_water=jnp.array([2.]),
        excess_ice=jnp.full_like(state.soil.ice,.5),aquifer_baseline=jnp.array([100.]),
        hydrologically_active=jnp.array([True]),unresolved_snow=jnp.array([unresolved]))


def test_real_water_step_endpoint_and_gradient_keep_complete_storage():
    def run(rain):
        out=advance(INITIAL,BOUNDARY._replace(rain=rain))
        boundary=mapped(out.state)
        diagnostic=soil_column_water_storage(boundary.stores)
        return diagnostic.total[0],(out,boundary)
    total,(out,boundary)=jax.jit(run)(.001)
    assert out.valid and jnp.all(boundary.valid)
    # Plant + excess ice minus the source aquifer baseline; no dropped layers.
    np.testing.assert_allclose(total,total_water(out.state)+2.+4.*.5-100.,atol=1e-10)
    ad=jax.grad(lambda rain:run(rain)[0])(.001)
    epsilon=1e-7
    fd=(run(.001+epsilon)[0]-run(.001-epsilon)[0])/(2*epsilon)
    np.testing.assert_allclose(ad,fd,rtol=1e-6,atol=1e-5)


@pytest.mark.parametrize('unresolved',[False,True])
def test_resolved_mixed_phase_and_unresolved_snow_preserve_mass(unresolved):
    snow=SnowLayers(jnp.array([10.,4.,0.]),jnp.array([-5.*333700.,-4.*333700.,0.]),jnp.array([.1,.05,0.]))
    state=INITIAL._replace(snow=snow)
    out=mapped(state,unresolved)
    assert jnp.all(out.valid)
    np.testing.assert_allclose(soil_column_water_storage(out.stores).total[0],total_water(state)+2.+2.-100.,atol=1e-10)
    if unresolved:
        assert out.stores.unresolved_snow[0]==14.
        assert not jnp.any(out.stores.snow_active)
    else:
        np.testing.assert_allclose(out.stores.snow_liquid[0],[5.,0.,0.])
        np.testing.assert_allclose(out.stores.snow_ice[0],[5.,4.,0.])


def test_reject_missing_column_axis_and_invalid_physical_snow():
    with pytest.raises(ValueError,match='column/all-ground'):
        physical_water_storage(INITIAL,plant_water=0.,excess_ice=0.,aquifer_baseline=0.,hydrologically_active=True,unresolved_snow=False)
    bad=INITIAL._replace(snow=INITIAL.snow._replace(water=jnp.array(-1.)))
    assert not jnp.all(mapped(bad).valid)
