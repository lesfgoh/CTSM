import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.phenology_memory import cold_site_phenology,update_phenology_memory

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/phenology_memory_reference.json').read_text())


def initial(c):
    initialized=cold_site_phenology(2,c['start_day'])
    state=initialized.state._replace(model_date=jnp.asarray(c['model_date'],jnp.int32))
    if c.get('custom_history'):
        state=state._replace(temperature_memory=jnp.arange(10.)-5.,
            liquid_memory=jnp.broadcast_to(jnp.arange(1.,11.)/20.,(2,10)),
            suction_memory=jnp.broadcast_to(-100.*jnp.arange(1.,11.),(2,10)))
    return initialized,state


def advance(state,c,**changes):
    args=dict(patch_temperature24=jnp.array(c['temperature']),patch_canopy_area=jnp.array(c['area']),
        soil_liquid_volume=jnp.array(c['liquid']),soil_temperature=jnp.array(c['soil_temperature']),
        soil_suction=jnp.array(c['suction']),root_fraction=jnp.array(c['roots']),max_rooting_index=c['root_index'])
    args.update(changes)
    return update_phenology_memory(state,**args)


def flatten_cold(s):
    return jnp.concatenate((jnp.array([s.model_date,s.growing_degree_days,s.cold_status,s.cold_on_date,
        s.cold_off_date,s.chilling_days,s.cold_day_count,s.cold_days_on,s.cold_days_off]),
        s.drought_status,s.drought_on_date,s.drought_off_date,s.drought_days_on,s.drought_days_off,s.elongation,
        s.temperature_memory,s.liquid_memory.ravel(),s.suction_memory.ravel()))


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_cold_defaults_calendar_offsets_and_daily_memory(c):
    initialized,state=initial(c)
    assert initialized.valid
    np.testing.assert_allclose(flatten_cold(initialized.state),c['expected_cold'],rtol=1e-13,atol=1e-13)
    out=jax.jit(lambda s:advance(s,c))(state)
    assert out.valid
    actual=jnp.concatenate((jnp.atleast_1d(out.temperature),out.liquid,out.suction,out.root_scratch.ravel(),
        jnp.atleast_1d(out.state.model_date),out.state.temperature_memory,out.state.liquid_memory.ravel(),
        out.state.suction_memory.ravel()))
    np.testing.assert_allclose(actual,c['expected_memory'],rtol=1e-13,atol=1e-10)
    np.testing.assert_array_equal(out.state.temperature_memory[1:],state.temperature_memory[:-1])
    np.testing.assert_array_equal(out.state.liquid_memory[:,1:],state.liquid_memory[:,:-1])
    assert out.state.growing_degree_days==state.growing_degree_days
    assert out.state.model_date==state.model_date+1


def test_repeated_history_shifts_and_root_and_temperature_gradients():
    c=REFERENCE['cases'][0];_,state=initial(c)
    def step(s,_):
        out=advance(s,c)
        return out.state,out.valid
    final,valid=jax.jit(lambda s:jax.lax.scan(step,s,None,length=12))(state)
    assert jnp.all(valid) and final.model_date==12
    np.testing.assert_allclose(final.temperature_memory,jnp.full(10,21.85),atol=1e-12)
    np.testing.assert_allclose(final.liquid_memory[:,0],final.liquid_memory[:,-1],rtol=1e-13)
    temperature=lambda t:advance(state,c,patch_temperature24=t).temperature
    np.testing.assert_allclose(jax.grad(temperature)(jnp.array(c['temperature'])),[.25,.75],rtol=1e-13)
    water=lambda w:advance(state,c,soil_liquid_volume=w).liquid[0]
    jac=jax.grad(water)(jnp.array(c['liquid']))
    np.testing.assert_allclose(jac,[0.,2./9.,3./9.,4./9.],rtol=1e-13)
    eps=1e-5;values=jnp.array(c['liquid'])
    fd=(water(values.at[2].add(eps))-water(values.at[2].add(-eps)))/(2.*eps)
    np.testing.assert_allclose(jac[2],fd,rtol=1e-10)
    suction=lambda s:advance(state,c,soil_suction=s).suction[0]
    np.testing.assert_allclose(jax.grad(suction)(jnp.array(c['suction'])),[0.,0.,1./3.,0.],rtol=1e-13)


def test_batch_unused_payloads_and_bare_patch_fallback():
    c=REFERENCE['cases'][0]
    state=cold_site_phenology(2,jnp.array([1,32])).state
    out=jax.jit(lambda s:advance(s,c))(state)
    assert jnp.all(out.valid) and out.state.liquid_memory.shape==(2,2,10)
    np.testing.assert_allclose(out.liquid[0],out.liquid[1],rtol=1e-13)
    _,single=initial(c)
    bare=advance(single,c,patch_canopy_area=jnp.zeros(2),patch_temperature24=jnp.array([285.,jnp.nan]))
    assert bare.valid
    np.testing.assert_allclose(bare.temperature,11.85,atol=1e-12)
    ignored=advance(single,c,soil_liquid_volume=jnp.array([jnp.nan,.1,.2,.3]),
        soil_temperature=jnp.array([jnp.nan,271.15,271.150001,270.]),
        soil_suction=jnp.array([jnp.nan,jnp.nan,-300.,jnp.nan]))
    assert ignored.valid
    np.testing.assert_allclose(ignored.liquid,advance(single,c).liquid,rtol=1e-13)
    np.testing.assert_allclose(ignored.suction,advance(single,c).suction,rtol=1e-13)


def test_memory_rejects_invalid_domains_and_layouts():
    c=REFERENCE['cases'][0];_,state=initial(c)
    assert not cold_site_phenology(2,0).valid and not cold_site_phenology(2,366).valid
    assert not advance(state,c,patch_canopy_area=jnp.array([-1.,3.])).valid
    assert not advance(state,c,soil_liquid_volume=jnp.array([.1,-.2,.2,.3])).valid
    assert not advance(state,c,soil_suction=jnp.array([-10.,-100.,jnp.nan,-900.])).valid
    assert not advance(state,c,max_rooting_index=0).valid
    with pytest.raises(ValueError,match='integer'):cold_site_phenology(2,1.)
    with pytest.raises(ValueError,match='integer'):advance(state._replace(model_date=1.),c)
    with pytest.raises(ValueError,match='ten-day'):advance(state._replace(temperature_memory=jnp.zeros(9)),c)
