import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.state.carbon import CohortCarbonPools
from gpu_ctsm.demography.seeds import release_reproduction,site_seed_rain,distribute_seed_rain
from gpu_ctsm.demography.seeds import DefaultSeedBank,default_seed_bank_step,seed_litter_boundary

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/seeds_reference.json').read_text())


def run(case,scale=1.):
    zero=jnp.zeros(3)
    pools=CohortCarbonPools(jnp.zeros((3,1)),zero,zero,zero,
        jnp.array([.3,.5,.8]),scale*jnp.array([.02,.04,.1]))
    release=release_reproduction(pools,jnp.array([.01,.02,.03]),mass_fraction=.4 if case==5 else 1.)
    count=jnp.array([10.,20.,0. if case==4 else 5.])
    derivative=jnp.array([-.1,-.2,0. if case==4 else -.4])
    rain=site_seed_rain(release.released,pools.storage,count,derivative,jnp.array([.2,.7,1.]),jnp.array([0,1,0]),2)
    distribution=distribute_seed_rain(rain,100.,jnp.array([50.,30.,20.]),jnp.ones(2,bool),
        jnp.array([.365,.73]),jnp.array([.1,.2]),jnp.array([.2,.4]),dispersal=case%2==1,
        nocomp_labels=jnp.array([0,1,-1]) if case>=2 else None)
    return release,rain,distribution


@pytest.mark.parametrize('case',range(6))
def test_c12_release_and_seed_distribution_match_compiled_native_bodies(case):
    release,rain,distribution=jax.jit(lambda:run(case))()
    assert release.valid and rain.valid and distribution.valid
    values=REFERENCE['cases'][case]
    np.testing.assert_allclose(release.pools.reproduction,values[:3],rtol=1e-14,atol=1e-16)
    np.testing.assert_allclose(release.reference,values[3:6],rtol=1e-14,atol=1e-16)
    np.testing.assert_allclose(release.released,values[6:9],rtol=1e-14)
    np.testing.assert_allclose(rain.total,values[9:11],rtol=1e-14)
    np.testing.assert_allclose(rain.dying_storage,values[11:14],rtol=1e-14)
    np.testing.assert_allclose(distribution.local,np.array(values[14:20]).reshape(2,3).T,rtol=1e-14)
    np.testing.assert_allclose(distribution.external,np.array(values[20:26]).reshape(2,3).T,rtol=1e-14)
    np.testing.assert_allclose(distribution.exported,values[26:],rtol=1e-14)
    assert abs(distribution.residual)<1e-12
    if case>=2:
        # Imported neighbors remain on the bare-labeled patch under nocomp.
        np.testing.assert_allclose(distribution.external[-1],[.001,.002])


def test_reproductive_release_preserves_allocations_and_joint_rain_gradient():
    value=lambda scale:jnp.sum(run(3,scale)[2].local*jnp.array([50.,30.,20.])[:,None])+jnp.sum(run(3,scale)[2].exported)
    derivative=jax.jit(jax.grad(value))(1.);epsilon=1e-4
    np.testing.assert_allclose(derivative,(value(1.+epsilon)-value(1.-epsilon))/(2*epsilon),rtol=1e-10)
    np.testing.assert_allclose(derivative,.02*10.+.04*20.+.1*5.)
    released,rain,_=run(0)
    np.testing.assert_array_equal(released.pools.storage,[.3,.5,.8])
    np.testing.assert_array_equal(released.pools.reproduction,0.)
    np.testing.assert_allclose(released.reference,-jnp.array([.01,.02,.03]))


def test_unrepresented_seed_rain_and_invalid_maps_cannot_be_accepted():
    release,rain,_=run(0)
    bad=distribute_seed_rain(rain,100.,jnp.array([100.]),jnp.ones(2,bool),
        jnp.zeros(2),jnp.zeros(2),jnp.zeros(2),nocomp_labels=jnp.array([0]))
    assert not bad.valid and bad.residual>0.
    invalid=site_seed_rain(release.released,jnp.ones(3),jnp.ones(3),-jnp.ones(3),
        jnp.ones(3),jnp.array([0,1,2]),2)
    assert not invalid.valid
    prior=release.pools._replace(reproduction=jnp.ones(3))
    bad=release_reproduction(prior,jnp.zeros(3),mass_fraction=2.)
    assert not bad.valid
    jax.tree.map(np.testing.assert_array_equal,bad.pools,prior)


def bank_inputs(case):
    seed=jnp.array([0.,.1,2.,.03]);germ=jnp.array([.2,.3,.4,.5])
    if case==4:seed=jnp.zeros(4);germ=jnp.zeros(4)
    return (DefaultSeedBank(seed,germ),jnp.array([.4,.1,.02,0.]),jnp.array([.2,.3,0.,.01]),
        jnp.array([2.,4.,5.,6.]),jnp.array([10.,5.,2.,100.]),jnp.array([1,2,3,4]),
        0 if case==1 else 1 if case==2 else 2,
        jnp.full(4,2) if case==3 else jnp.array([2,2,4,0]))


@pytest.mark.parametrize('case',range(5))
def test_default_seed_stocks_and_phenology_gates_match_compiled_original_bodies(case):
    reference=json.loads((Path(__file__).parents[1]/'fixtures/seed_bank_reference.json').read_text())
    out=jax.jit(default_seed_bank_step)(*bank_inputs(case))
    assert out.valid
    expected=reference['cases'][case]
    for value,start in ((out.state.viable,0),(out.state.germinated,4),
            (out.viable_decay,8),(out.germinated_decay,12),(out.germination,16)):
        np.testing.assert_allclose(value,expected[start:start+4],rtol=1e-14,atol=1e-16)
    np.testing.assert_allclose(out.residual,0.,atol=1e-15)
    args=list(bank_inputs(case))
    args[0]=jax.tree.map(lambda x:x[None,:],args[0]);args[1]=args[1][None,:];args[2]=args[2][None,:]
    patch=default_seed_bank_step(*args)
    boundary=seed_litter_boundary(patch,jnp.ones(1),
        jnp.array([[.4,.35,.25],[.3,.4,.3],[.2,.3,.5],[.5,.2,.3]]),jnp.array([.6,.3,.1]))
    assert boundary.valid
    np.testing.assert_allclose(boundary.daily_mass,np.array(expected[20:]).reshape(3,3).T,rtol=1e-14,atol=1e-16)
    if case==4:
        np.testing.assert_array_equal(out.germination,0.)
        assert jnp.any(out.state.viable>0.)


def test_seed_stock_failure_rolls_back_and_accepted_decay_gradient_closes():
    args=list(bank_inputs(3));old=args[0]
    args[3]=jnp.full(4,10000.)
    bad=default_seed_bank_step(*args)
    assert not bad.valid
    jax.tree.map(np.testing.assert_array_equal,bad.state,old)
    args=list(bank_inputs(3))
    def total(scale):
        out=default_seed_bank_step(*args[:3],args[3]*scale,*args[4:])
        return jnp.sum(out.state.viable+out.state.germinated)
    derivative=jax.jit(jax.grad(total))(1.);epsilon=1e-4
    np.testing.assert_allclose(derivative,(total(1.+epsilon)-total(1.-epsilon))/(2*epsilon),rtol=1e-8)
    assert derivative<0.
