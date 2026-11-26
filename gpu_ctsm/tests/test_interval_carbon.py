import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.driver.evolving_interval import evolving_interval_step
from gpu_ctsm.state.carbon import CohortCarbonRates,CohortCarbonTotals,DailyCarbonState
from gpu_ctsm.biogeochem.carbon_balance import accumulate_carbon_totals
from test_evolving_interval import initial,storage,melt


def integrate(scale):
    def advance(s,time,dt):
        p=melt(1000.,maximum=600.)(s,time,dt)
        # Different cohort/time rates: final-rate * duration would be wrong.
        g=scale*jnp.array([1.,2.])*(time+.5*dt)
        return p._replace(rates=CohortCarbonRates(g,.3*g,jnp.zeros(2)))
    return evolving_interval_step(advance,initial(),1800.,storage,
        minimum_timestep=1.,max_attempts=80,rate_template=CohortCarbonRates(*(jnp.zeros(2) for _ in range(3))))


def test_only_accepted_rates_are_integrated_with_clock_and_daily_units():
    out=jax.jit(integrate)(1e-9)
    assert out.valid and jnp.any(out.trace.used&~out.trace.accepted)
    expected=1e-9*jnp.array([1.,2.])*1800.**2/2.
    np.testing.assert_allclose(out.integrated_rates.gross,expected,rtol=1e-13)
    day=DailyCarbonState(*(jnp.zeros(2) for _ in range(4)))
    accumulated=accumulate_carbon_totals(day,CohortCarbonTotals(*out.integrated_rates),out.elapsed)
    assert jnp.all(accumulated.valid)
    np.testing.assert_allclose(accumulated.state.gross,expected,rtol=1e-13)
    np.testing.assert_array_equal(accumulated.state.elapsed,jnp.full(2,1800.))


def test_integrated_carbon_gradient_survives_rejected_steps():
    f=lambda scale:integrate(scale).integrated_rates.gross.sum()
    gradient=jax.jit(jax.grad(f))(1e-9)
    np.testing.assert_allclose(gradient,3.*1800.**2/2.,rtol=1e-13)


def test_rate_template_is_required_and_nonfinite_rate_invalidates_transaction():
    def bad(s,t,dt):return melt()(s,t,dt)._replace(rates={'gpp':jnp.array(jnp.nan)})
    out=evolving_interval_step(bad,initial(),1800.,storage,minimum_timestep=900.,max_attempts=4,
        rate_template={'gpp':jnp.array(0.)})
    assert out.failed and not out.valid and out.integrated_rates['gpp']==0.
    with pytest.raises(ValueError,match='rate_template'):
        evolving_interval_step(bad,initial(),1800.,storage,max_attempts=1)


def test_batched_cohort_rates_refine_the_shared_grid_and_accumulate_once():
    state=jax.tree.map(lambda a,b:jnp.stack((jnp.asarray(a),jnp.asarray(b))),initial(1.),initial(2.))
    matrix=jnp.array([[1.,2.],[3.,4.]])*1e-9
    def advance(s,t,dt):
        p=melt()(s,t,dt)
        rates=matrix.at[1,1].set(jnp.where(dt>600.,jnp.nan,matrix[1,1]))
        return p._replace(rates=CohortCarbonRates(rates,.3*matrix,jnp.zeros((2,2))))
    template=CohortCarbonRates(*(jnp.zeros((2,2)) for _ in range(3)))
    out=jax.jit(lambda s:evolving_interval_step(advance,s,1800.,storage,
        minimum_timestep=10.,max_attempts=100,rate_template=template))(state)
    assert jnp.all(out.valid)
    np.testing.assert_allclose(out.integrated_rates.gross,matrix*1800.,rtol=1e-13)
    assert jnp.any(out.trace.used&~out.trace.accepted)
