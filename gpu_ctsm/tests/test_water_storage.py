"""Native water mass and river conversion, signed baselines and full depth."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.water_storage import SoilColumnWaterStores,soil_column_water_storage,gridcell_water_storage
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/water_storage_reference.json').read_text())


def stores(c):
    return SoilColumnWaterStores(*(jnp.arange(2)>=2-c['snow_layers'] if k=='snow_active' else jnp.array(c[k]) for k in SoilColumnWaterStores._fields))


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_native_soil_inventory_and_river_conversion(case):
    mass=jax.jit(soil_column_water_storage)(stores(case))
    grid=gridcell_water_storage(jnp.atleast_1d(mass.total),jnp.ones(1),case['river_volume'],case['grid_area_km2'])
    assert mass.valid and grid.valid
    np.testing.assert_allclose([mass.liquid,mass.ice,grid.total],case['expected'],rtol=2e-14,atol=1e-12)


def test_complete_grid_weights_deep_ground_excess_ice_and_gradients():
    a=soil_column_water_storage(stores(REFERENCE['cases'][0]));b=soil_column_water_storage(stores(REFERENCE['cases'][2]))
    assert b.total<0. and b.valid  # source permits signed net aquifer storage
    mass=jnp.array([a.total,b.total]);weights=jnp.array([.3,.7])
    grid=gridcell_water_storage(mass,weights,2000.,2.)
    np.testing.assert_allclose(grid.total,jnp.dot(mass,weights)+1.,rtol=1e-14)
    np.testing.assert_array_equal(jax.grad(lambda x:gridcell_water_storage(x,weights,0.,2.).total)(mass),weights)
    assert not gridcell_water_storage(mass,weights*.5,0.,2.).valid
    c=stores(REFERENCE['cases'][0])
    gradient=jax.grad(lambda excess:soil_column_water_storage(c._replace(excess_ice=excess)).total)(c.excess_ice)
    np.testing.assert_array_equal(gradient,jnp.ones(3))


def test_inactive_aquifer_and_snow_values_do_not_poison_inventory():
    c=stores(REFERENCE['cases'][4])._replace(snow_liquid=jnp.full(2,jnp.nan),snow_ice=jnp.full(2,jnp.nan),
        hydrologically_active=jnp.array(False),aquifer=jnp.array(jnp.nan))
    assert soil_column_water_storage(c).valid
    assert not soil_column_water_storage(c._replace(soil_liquid=jnp.full(3,jnp.nan))).valid
