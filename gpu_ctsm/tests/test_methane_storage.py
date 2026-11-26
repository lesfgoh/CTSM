"""Physical water inventory feeds NEXT gas record, atomically and with AD."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_methane_zone import setup as zone_setup
from gpu_ctsm.biogeophys.water_storage import SoilColumnWaterStores
from gpu_ctsm.driver.methane_checkpoint import cold_methane_checkpoint
from gpu_ctsm.driver.methane_storage import (LaggedWaterStorage,WaterCoupledMethaneCheckpoint,methane_with_water_storage,cold_water_coupled_methane_checkpoint)
R=json.loads((Path(__file__).parents[1]/'fixtures/methane_tws_mapping_reference.json').read_text())


def setup():
    _,f,p=zone_setup()
    stores=SoilColumnWaterStores(jnp.array([.4]),jnp.array([0.]),jnp.array([0.]),jnp.array([0.]),
        jnp.zeros((1,2)),jnp.zeros((1,2)),jnp.zeros((1,2),dtype=bool),jnp.array([5000.]),jnp.array([5000.]),jnp.array([True]),
        jnp.array([20.]),jnp.array([[10.,30.,80.,100.]]),jnp.array([[0.,20.,40.,0.]]),jnp.zeros((1,4)))
    c=WaterCoupledMethaneCheckpoint(cold_methane_checkpoint(3),LaggedWaterStorage(jnp.array(1000.),jnp.array(True)))
    return c,f,p,stores


def run(c,f,p,stores):
    return methane_with_water_storage(c,f,p,stores,jnp.ones(1),0.,1.,0,.9,R['slope'],R['intercept'],1800.,0.,.002,9.,
        30.*86400.,2.,10.*86400.)


def test_current_storage_changes_next_inundation_not_current_record():
    c,f,p,s=setup();out=run(c,f,p,s)
    altered=s._replace(soil_liquid=s.soil_liquid.at[0,3].add(100.));other=run(c,f,p,altered)
    assert out.committed and other.committed
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint.gas,other.checkpoint.gas)
    np.testing.assert_allclose(other.checkpoint.storage.value-out.checkpoint.storage.value,100.,rtol=1e-14)
    np.testing.assert_allclose(out.gas.inundation.fraction,R['slope']*1000.+R['intercept'],rtol=1e-14)
    second=run(out.checkpoint,f,p,s)
    assert second.committed
    np.testing.assert_allclose(second.gas.inundation.fraction,R['slope']*out.storage.total+R['intercept'],rtol=1e-14)


def test_invalid_current_inventory_restores_gas_and_lagged_storage_together():
    c,f,p,s=setup();bad=s._replace(excess_ice=s.excess_ice.at[0,3].set(-1.))
    out=run(c,f,p,bad)
    assert out.gas.committed and not out.committed
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint,c)


def test_source_first_tws_sentinel_is_not_replaced_by_current_storage():
    c,f,p,s=setup();c=cold_water_coupled_methane_checkpoint(3)
    out=run(c,f,p,s)
    source=json.loads((Path(__file__).parents[1]/'fixtures/water_storage_reference.json').read_text())
    assert c.storage.value==source['cold_tws']
    assert out.committed and out.gas.inundation.fraction==0.
    assert out.checkpoint.storage.initialized and out.checkpoint.storage.value==out.storage.total


def test_deep_storage_to_lagged_gas_export_gradient():
    c,f,p,s=setup()
    def response(delta):
        stores=s._replace(soil_liquid=s.soil_liquid.at[0,3].add(delta))
        first=run(c,f,p,stores)
        return run(first.checkpoint,f,p,stores).gas.gas.column.methane_flux
    derivative=jax.jit(jax.grad(response))(0.);eps=.1
    np.testing.assert_allclose(derivative,(response(eps)-response(-eps))/(2*eps),rtol=2e-6,atol=1e-12)
    assert jnp.isfinite(derivative) and abs(derivative)>0.
