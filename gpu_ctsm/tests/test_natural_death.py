from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_litter import inputs,REFERENCE
from gpu_ctsm.biogeochem.mortality import MortalityRates
from gpu_ctsm.demography.mortality import prepare_natural_death
from gpu_ctsm.biogeochem.turnover import carbon_total


def setup():
    (carbon,_,diameter,root,tissue),_,_=inputs(REFERENCE['cases'][0])
    carbon=carbon._replace(reproduction=jnp.zeros(1))
    plants=SimpleNamespace(carbon=carbon,diameter=diameter)
    def run(seed_fraction=.2,rate=.365,plants=plants):
        rates=MortalityRates(jnp.full(1,rate),*(jnp.zeros(1) for _ in range(5)),jnp.ones(1,bool))
        return prepare_natural_death(plants,jnp.array([10.]),rates,jnp.array([1]),100.,root,tissue,
            jnp.full(1,seed_fraction),.3,1./365.)
    return plants,run


def test_natural_death_preserves_surviving_pools_and_accounts_for_seed_and_disturbance():
    plants,run=setup();out=jax.jit(run)()
    assert out.valid and out.litter.valid
    np.testing.assert_allclose(out.dead_number,.007,rtol=1e-13)
    np.testing.assert_allclose(out.disturbance_number,.003,rtol=1e-13)
    np.testing.assert_allclose(out.number,9.993,rtol=1e-13)
    np.testing.assert_allclose(out.seed_carbon,plants.carbon.storage*.2*.007/100.,rtol=1e-13)
    np.testing.assert_allclose(out.litter.source+jnp.sum(out.seed_carbon),
        jnp.sum(carbon_total(plants.carbon)*out.dead_number)/100.,rtol=1e-13)
    assert abs(out.carbon_residual)<1e-12


def test_excessive_death_or_unreleased_reproduction_cannot_update_counts():
    plants,run=setup()
    bad=run(rate=1000.)
    assert not bad.valid
    np.testing.assert_array_equal(bad.number,[10.])
    unreleased=SimpleNamespace(carbon=plants.carbon._replace(reproduction=jnp.ones(1)),diameter=plants.diameter)
    bad=run(plants=unreleased)
    assert not bad.valid
    np.testing.assert_array_equal(bad.number,[10.])


def test_dying_storage_partition_gradient_and_batched_proposals():
    plants,run=setup()
    value=lambda f:jnp.sum(run(f).seed_carbon)
    derivative=jax.jit(jax.grad(value))(.2);epsilon=1e-5
    np.testing.assert_allclose(derivative,(value(.2+epsilon)-value(.2-epsilon))/(2*epsilon),rtol=1e-10)
    assert derivative>0.
    out=jax.jit(jax.vmap(run))(jnp.array([0.,.5,1.]))
    assert jnp.all(out.valid)
    assert out.seed_carbon[0,0]==0.
