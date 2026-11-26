"""Complete native disturbance-death litter/seed stocks and site diagnostics."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.patch_treefall import treefall_counts,treefall_mortality_litter
from gpu_ctsm.state.carbon import CohortCarbonPools
from gpu_ctsm.state.litter import TissueLitterParameters
from test_patch_litter import inputs,flatten

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/treefall_litter_reference.json').read_text())


def arguments(case,number=None,storage=None):
    a=lambda x:jnp.array([x])
    n=a(case['number']) if number is None else number
    counts=treefall_counts(n,a(case['rate']),a(case['layer']),a(bool(case['woody'])),
        case['area'],case['donation'],.8,.3,1./365.)
    pools=CohortCarbonPools(jnp.array([[.1,.2]]),a(.2),a(.1),a(.4),a(.5) if storage is None else storage,a(.6))
    parameters=TissueLitterParameters(a(bool(case['woody'])),a(.7),jnp.array([[.4,.35,.25]]),
        jnp.array([[.3,.4,.3]]),jnp.array([[.1,.2,.3,.4]]))
    return (inputs('donor'),inputs('recipient'),pools,counts.dead,a(case['diameter']),a(1),
        jnp.array([[.4,.6]]),parameters,a(case['storage_fraction']),case['area'],case['donation'],case['receiver_area'])


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_complete_original_mortality_litter_fluxes_stocks_seeds_and_diagnostics(case):
    out=jax.jit(treefall_mortality_litter)(*arguments(case))
    assert out.valid
    np.testing.assert_allclose(flatten(out.donor),case['donor'],rtol=3e-15,atol=1e-15)
    np.testing.assert_allclose(flatten(out.receiver),case['receiver'],rtol=3e-15,atol=1e-15)
    np.testing.assert_allclose(jnp.concatenate(jax.tree.leaves(out.diagnostics)),case['diagnostics'],rtol=3e-15,atol=1e-15)
    assert abs(out.carbon_residual)<1e-10
    for field in ('incoming','fragmented','seed_local','seed_external','seed_decay','germination'):
        jax.tree.map(np.testing.assert_array_equal,getattr(out.donor,field),getattr(inputs('donor'),field))
        jax.tree.map(np.testing.assert_array_equal,getattr(out.receiver,field),getattr(inputs('recipient'),field))
    np.testing.assert_array_equal(out.receiver.seeds.germinated,inputs('recipient').seeds.germinated)


def test_storage_and_count_derivatives_follow_independent_total_mass():
    c=REFERENCE['cases'][1]
    def value(storage):
        out=treefall_mortality_litter(*arguments(c,storage=storage))
        return out.dead_carbon
    gradient=jax.jit(jax.grad(value))(jnp.array([.5]))
    dead=c['number']*c['rate']/365.*.8
    np.testing.assert_allclose(gradient,dead,rtol=1e-15)
    def seed(storage):
        out=treefall_mortality_litter(*arguments(c,storage=storage))
        return jnp.sum(out.receiver.seeds.viable-inputs('recipient').seeds.viable)*c['receiver_area']
    grad=jax.jit(jax.grad(seed))(jnp.array([.5]))
    # treefall localization zero: seed spreads over receiver + remaining donor.
    np.testing.assert_allclose(grad,dead*.4*50./130.,rtol=2e-15)
    def stock(n):
        out=treefall_mortality_litter(*arguments(c,number=n))
        return jnp.sum(out.receiver.pools.leaf)
    epsilon=1e-3
    np.testing.assert_allclose(jax.jit(jax.grad(stock))(jnp.array([10.])),
        (stock(jnp.array([10.+epsilon]))-stock(jnp.array([10.-epsilon])))/(2*epsilon),rtol=1e-7)


def test_invalid_seed_partition_root_profile_and_pft_roll_back_every_field():
    base=arguments(REFERENCE['cases'][1])
    for index,bad in ((8,jnp.array([1.1])),(6,jnp.array([[.4,.5]])),(5,jnp.array([-1]))):
        args=list(base);args[index]=bad;out=treefall_mortality_litter(*args)
        assert not out.valid
        jax.tree.map(np.testing.assert_array_equal,out.donor,base[0])
        jax.tree.map(np.testing.assert_array_equal,out.receiver,base[1])
        assert all(jnp.all(x==0.) for x in out.diagnostics)


def test_inactive_nan_cohort_is_skipped_in_stocks_and_reverse_ad():
    args=list(arguments(REFERENCE['cases'][1]))
    args[2]=jax.tree.map(lambda x:jnp.concatenate((x,jnp.full_like(x,jnp.nan))),args[2])
    for index in (3,4,8):args[index]=jnp.concatenate((args[index],jnp.array([jnp.nan])))
    args[5]=jnp.array([1,-1]);args[6]=jnp.array([[.4,.6],[jnp.nan,jnp.nan]])
    args[7]=jax.tree.map(lambda x:jnp.concatenate((x,x)),args[7])
    active=jnp.array([True,False])
    out=jax.jit(lambda d:treefall_mortality_litter(*args[:3],d,*args[4:],active=active))(args[3])
    assert out.valid
    grad=jax.jit(jax.grad(lambda d:jnp.sum(treefall_mortality_litter(*args[:3],d,*args[4:],active=active).receiver.pools.leaf)))(args[3])
    assert jnp.all(jnp.isfinite(grad)) and grad[1]==0.
