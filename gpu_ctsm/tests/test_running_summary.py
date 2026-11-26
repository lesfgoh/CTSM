import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.running_summary import initialize_fixed_window,update_fixed_window

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/running_summary_reference.json').read_text())


def flatten(s):
    return jnp.array([s.index,s.current_mean,s.mean,s.current_minimum,s.minimum,s.current_maximum,s.maximum])


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_fixed_window_offsets_means_extrema_and_reset(c):
    init=initialize_fixed_window(c['initial'],c['update_period'],period=c['period'],offset=c['offset'])
    assert init.valid
    def step(state,value):
        out=update_fixed_window(state,value)
        return out.state,(flatten(out.state),out.valid)
    final,(snapshots,valid)=jax.jit(lambda s,v:jax.lax.scan(step,s,v))(init.state,jnp.array(c['values']))
    assert jnp.all(valid)
    actual=jnp.concatenate((flatten(init.state)[None,:],snapshots),axis=0)
    np.testing.assert_allclose(actual,c['expected'],rtol=1e-13,atol=1e-12)


def test_reported_mean_holds_and_initial_minimum_survives_first_window():
    state=initialize_fixed_window(288.15,3600.).state
    for i in range(23):
        out=update_fixed_window(state,300.)
        assert out.valid and not out.completed and out.state.mean==288.15
        state=out.state
    last=update_fixed_window(state,300.)
    assert last.completed and last.state.index==0
    np.testing.assert_allclose(last.state.mean,300.,rtol=1e-13)
    assert last.state.minimum==288.15 and last.state.maximum==300.
    assert last.state.current_minimum==jnp.finfo(jnp.float64).max


def test_fixed_summary_batch_and_complete_window_gradient():
    initial=initialize_fixed_window(jnp.array([288.15,290.]),3600.)
    def response(value):
        def step(state,_):return update_fixed_window(state,value).state,None
        return jax.lax.scan(step,initial.state,None,length=24)[0].mean
    values=jnp.array([300.,310.]);out=jax.jit(response)(values)
    np.testing.assert_allclose(out,values,rtol=1e-13)
    np.testing.assert_allclose(jax.jacrev(response)(values),jnp.eye(2),rtol=1e-13)
    eps=1e-4
    np.testing.assert_allclose(jax.grad(lambda x:response(jnp.array([x,310.]))[0])(300.),
        (response(values.at[0].add(eps))[0]-response(values.at[0].add(-eps))[0])/(2*eps),rtol=1e-8)


def test_invalid_cadence_offset_value_and_counter_are_rejected():
    assert not initialize_fixed_window(288.15,1000.).valid
    assert not initialize_fixed_window(288.15,1800.,offset=900.).valid
    assert not initialize_fixed_window(288.15,1800.,offset=-1800.).valid
    assert not initialize_fixed_window(288.15,0.).valid
    state=initialize_fixed_window(288.15,1800.).state
    assert not update_fixed_window(state,jnp.nan).valid
    assert not update_fixed_window(state._replace(index=state.definition.count),300.).valid
    with pytest.raises(ValueError,match='integer'):update_fixed_window(state._replace(index=0.),300.)
