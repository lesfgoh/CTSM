import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.driver.monthly import initialize_monthly,accumulate_monthly,monthly_means


def test_month_bounds_split_integrals_conservatively_and_mask_incomplete_means():
    initial=initialize_monthly(jnp.array([0.,10.,30.]),{'carbon':jnp.zeros(2),'water':0.})
    assert initial.valid
    run=jax.jit(accumulate_monthly)
    first=run(initial.state,0.,15.,{'carbon':jnp.array([30.,-15.]),'water':6.},accepted=True)
    assert first.valid
    np.testing.assert_allclose(first.state.integrals['carbon'],[[20.,-10.],[10.,-5.]])
    means,complete=monthly_means(first.state)
    np.testing.assert_array_equal(complete,[True,False])
    np.testing.assert_array_equal(means['carbon'][0],[2.,-1.])
    assert jnp.all(jnp.isnan(means['carbon'][1]))
    final=run(first.state,15.,30.,{'carbon':jnp.array([60.,30.]),'water':3.},accepted=True)
    assert final.valid
    means,complete=monthly_means(final.state)
    assert jnp.all(complete)
    np.testing.assert_allclose(jnp.sum(final.state.integrals['carbon'],axis=0),[90.,15.])
    np.testing.assert_allclose(means['water'],[.4,.25])


def test_rejected_duplicate_gap_and_nonfinite_records_never_advance_monthly_state():
    initial=initialize_monthly(jnp.array([0.,10.,20.]),0.).state
    for start,stop,value,accepted in [(0.,10.,1.,False),(1.,10.,1.,True),(0.,21.,1.,True),
            (0.,0.,1.,True),(0.,10.,jnp.nan,True)]:
        out=accumulate_monthly(initial,start,stop,value,accepted=accepted)
        assert not out.valid
        jax.tree.map(np.testing.assert_array_equal,out.state,initial)
    first=accumulate_monthly(initial,0.,10.,2.,accepted=True)
    repeated=accumulate_monthly(first.state,0.,10.,2.,accepted=True)
    assert not repeated.valid
    jax.tree.map(np.testing.assert_array_equal,repeated.state,first.state)


def test_monthly_parameter_gradient_preserves_all_accepted_amounts():
    initial=initialize_monthly(jnp.array([0.,10.,20.]),0.).state
    def total(scale):
        out=accumulate_monthly(initial,0.,20.,scale*30.,accepted=True)
        return jnp.sum(out.state.integrals)
    np.testing.assert_allclose(jax.jit(jax.grad(total))(2.),30.)
