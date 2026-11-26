"""Source water table and mapped TWS feed the accepted gas checkpoint."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_methane_zone import setup
from gpu_ctsm.driver.methane_checkpoint import cold_methane_checkpoint
from gpu_ctsm.driver.methane_hydrology import methane_from_hydrology
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_tws_mapping_reference.json').read_text())


def run(c,f,p,tws):
    return methane_from_hydrology(c,f,p,tws,REFERENCE['slope'],REFERENCE['intercept'],.9,1800.,0.,.002,9.,30.*86400.,2.,10.*86400.)


def test_native_index_and_mapped_tws_to_cold_gas_step():
    _,f,p=setup();c=cold_methane_checkpoint(3)
    out=jax.jit(lambda tws:run(c,f,p,tws))(1000.)
    assert out.committed and out.water_table.layer==2
    np.testing.assert_allclose(out.checkpoint.column.inundation.fraction,REFERENCE['slope']*1000.+REFERENCE['intercept'],rtol=1e-14)
    assert not out.checkpoint.column.inundation.first_step


def test_invalid_tws_rolls_back_entire_checkpoint():
    _,f,p=setup();c=cold_methane_checkpoint(3)
    out=run(c,f,p,jnp.nan)
    assert not out.committed
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint,c)


def test_total_storage_to_gas_flux_gradient_uses_native_mapped_slope():
    _,f,p=setup();c=cold_methane_checkpoint(3)
    objective=lambda tws:run(c,f,p,tws).gas.column.methane_flux
    derivative=jax.jit(jax.grad(objective))(1000.);eps=.1
    np.testing.assert_allclose(derivative,(objective(1000.+eps)-objective(1000.-eps))/(2*eps),rtol=2e-6,atol=1e-12)
    assert jnp.isfinite(derivative) and abs(derivative)>0.
