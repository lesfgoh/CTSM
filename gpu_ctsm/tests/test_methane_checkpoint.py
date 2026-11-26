"""Compiled cold fields and atomic annual/two-zone/lagged-oxygen checkpoint."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_methane_zone import setup
from gpu_ctsm.driver.methane_checkpoint import cold_methane_checkpoint,methane_checkpoint_step
COLD=json.loads((Path(__file__).parents[1]/'fixtures/methane_cold_reference.json').read_text())


def run(checkpoint,forcing,params):
    return methane_checkpoint_step(checkpoint,forcing,params,1,1800.,.4,0.,.002,9.,30.*86400.,2.,10.*86400.)


def test_source_cold_soil_fields():
    c=cold_methane_checkpoint(3);v=COLD['values']
    for zone,suffix in [(c.column.unsaturated,'unsat'),(c.column.saturated,'sat')]:
        for field,source in [('methane','conc_ch4'),('oxygen','conc_o2')]:np.testing.assert_array_equal(getattr(zone,field),v[source+'_'+suffix])
        np.testing.assert_array_equal(zone.layer_redox,v['layer_sat_lag'])
        for field,source in [('methane','conc_ch4_surface_layer'),('oxygen','conc_o2_surface_layer'),('thickness','surface_layer_thickness')]:
            np.testing.assert_array_equal(jnp.atleast_1d(getattr(zone.surface,field)),v[source+'_'+suffix])
    for field,source in [('fraction','finundated'),('pre_snow','finundated_pre_snow'),('lagged_fraction','finundated_lag'),('lagged_runoff','qflx_surf_lag')]:
        np.testing.assert_array_equal(jnp.atleast_1d(getattr(c.column.inundation,field)),v[source])
    for field,source in [('unsaturated_demand','o2_decomp_depth_unsat'),('saturated_demand','o2_decomp_depth_sat'),('unsaturated_stress','o2stress_unsat'),('saturated_stress','o2stress_sat')]:
        np.testing.assert_array_equal(getattr(c.oxygen,field),v[source])
    assert not c.annual.initialized and c.column.inundation.first_step
    assert v['annavg_somhr']==[1e36] and v['annavg_finrw']==[1e36]
    np.testing.assert_array_equal(jnp.array(c.annual[:5]),0.)


def test_cold_step_populates_lagged_oxygen_and_annual_accumulators():
    _,f,p=setup();old=cold_methane_checkpoint(3)
    out=jax.jit(lambda c:run(c,f,p))(old)
    assert out.committed
    assert out.checkpoint.annual.elapsed==1800. and not out.checkpoint.annual.initialized
    assert not out.checkpoint.column.inundation.first_step
    np.testing.assert_array_equal(out.checkpoint.oxygen.unsaturated_demand,out.column.unsaturated.competition.realized.oxygen_decomposition)
    np.testing.assert_array_equal(out.checkpoint.oxygen.unsaturated_stress,out.column.unsaturated.competition.oxygen_stress)
    assert abs(out.column.methane_residual)<1e-10 and abs(out.column.oxygen_residual)<1e-10


def test_failed_record_restores_history_first_flag_and_oxygen_diagnostics():
    _,f,p=setup();old=cold_methane_checkpoint(3)
    bad=f._replace(soil=f.soil._replace(temperature=f.soil.temperature.at[0].set(jnp.nan)))
    out=run(old,bad,p)
    assert not out.committed
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint,old)


def test_rollover_history_is_available_to_same_call_production():
    _,f,p=setup();old=cold_methane_checkpoint(3)
    old=old._replace(annual=old.annual._replace(elapsed=jnp.array(365.*86400.-1800.),
        temporary_respiration=jnp.array(.002),temporary_inundation=jnp.array(.0006)))
    out=run(old,f,p)
    assert out.committed and out.checkpoint.annual.initialized
    np.testing.assert_allclose(out.checkpoint.annual.inundation,.3,rtol=1e-14)
    assert out.checkpoint.annual.elapsed==0. and out.checkpoint.annual.temporary_respiration==0.
