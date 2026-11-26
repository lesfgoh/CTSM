import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_non_aquifer_water_cycle import advance
from test_soil_gas_boundary import coupled
from test_physical_biogeochemical_record import inputs,run


def test_non_aquifer_water_drives_soil_gas_and_clock_with_baseline_cancellation():
    old,record,held,_=inputs();water=advance()
    record=record._replace(interval=record.interval._replace(state=record.interval.state._replace(land=water.state)))
    held=held._replace(water_stores=held.water_stores._replace(aquifer_baseline=jnp.atleast_1d(water.state.aquifer.water)))
    out=jax.jit(run)(old,record,held,water)
    assert out.committed and out.checkpoint.day.clock.step==1
    assert abs(out.biogeochemistry.carbon_residual)<1e-8
    bad=held._replace(water_stores=held.water_stores._replace(aquifer_baseline=held.water_stores.aquifer_baseline+1.))
    failed=run(old,record,bad,water)
    assert not failed.committed and failed.checkpoint.day.failed
    jax.tree.map(np.testing.assert_array_equal,failed.checkpoint.biogeochemistry,old.biogeochemistry)


def test_source_lateral_parameter_gradient_reaches_soil_and_gas():
    def response(scalar):
        out=coupled(advance(scalar))
        return jnp.sum(out.checkpoint.soil.pools.nitrogen.nitrate)+1e4*jnp.sum(out.checkpoint.gas.gas.column.unsaturated.methane)
    f=jax.jit(response);eps=1e-6
    ad=jax.jit(jax.grad(response))(.001)
    assert jnp.isfinite(ad) and ad!=0.
    np.testing.assert_allclose(ad,(f(.001+eps)-f(.001-eps))/(2*eps),rtol=1e-5,atol=1e-7)
