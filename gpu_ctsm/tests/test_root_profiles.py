import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.root_profiles import (source_root_profile,pft_root_stress,aggregate_pft_roots,
    consume_root_distribution,map_pft,RootDistribution,column_root_uptake)
REF=json.loads((Path(__file__).parents[1]/'fixtures/root_reference.json').read_text())
EDGES=jnp.array([0.,.05,.2,.5,1.])
IDS=jnp.array([0,1,1,2])


def test_shared_column_root_sink_uses_patch_transpiration_and_area():
    roots = RootDistribution(jnp.array([.8, .5, jnp.nan]),
        jnp.array([[1., 0.], [.25, .75], [jnp.nan, jnp.nan]]),
        jnp.array([True, True, False]))
    rate = jnp.array([2., 4., jnp.nan])
    weight = jnp.array([.75, .25, 0.])
    reduce = jax.jit(column_root_uptake)
    out = reduce(roots, rate, weight)
    assert out.valid
    np.testing.assert_allclose(out.sink, [1.75, .75])
    np.testing.assert_allclose(out.fractions, [.7, .3])
    assert out.unmet_demand == 0.
    dry = roots._replace(fractions=roots.fractions.at[1].set(0.))
    assert reduce(dry, rate, weight).unmet_demand == 1.
    np.testing.assert_array_equal(reduce(roots, jnp.zeros(3), weight).fractions, 0.)


def profiles():
    return jnp.stack([source_root_profile(EDGES,a,1.,mode=i+1).fractions for i,a in enumerate([.976,3.,7.])])


def stress_case(i):
    psi=jnp.array([-100.,-2000.,-15000.,-50000.]);temp=jnp.array([298.,270.,280.,285.])
    liquid=jnp.array([.2,.2,.1,.05]);closing=jnp.array([-150000.,-80000.,-100000.]);opening=jnp.array([-500.,-1000.,-500.])
    g=jnp.array([2.,1.,3.,4.])
    if i==1:g=jnp.zeros(4)
    if i==2:temp=jnp.full(4,270.)
    if i==3:
        closing=closing.at[0].set(-1000.);opening=opening.at[0].set(-100.);psi=jnp.full(4,-2000.)
    if i==4:g=jnp.array([2.,0.,0.,4.])
    if i==5:temp=temp.at[0].set(271.15);liquid=liquid.at[2].set(0.)
    stress=pft_root_stress(psi,temp,liquid,jnp.full(4,.45),profiles(),closing,opening,
        effective_porosity=jnp.array([.45,.4,.3,.45]))
    return stress,g


@pytest.mark.parametrize('i',range(12))
def test_compiled_source_profiles_and_prefix_modes(i):
    mode=i//3+1;count=[1,2,4][i%3];a=[.976,3.,7.][mode-1] if i<9 else 0.
    if i>=9:mode=i-8+1;count=4
    if i==11:mode=3;count=8;a=7.
    out=jax.jit(lambda a:source_root_profile(EDGES,a,1.,mode=mode,active_layers=count))(a)
    assert out.valid
    np.testing.assert_allclose(out.fractions,REF['profiles'][i],rtol=1e-13,atol=1e-14)
    np.testing.assert_allclose(out.fractions.sum(),1.,atol=1e-15)
    np.testing.assert_array_equal(out.fractions[count:],0.)


@pytest.mark.parametrize('i',range(6))
def test_compiled_pft_stress_lagged_conductance_and_renormalization(i):
    stress,g=stress_case(i)
    boundary=jax.jit(aggregate_pft_roots)(stress,IDS,g)
    assert jnp.all(stress.valid) and boundary.valid
    expected=np.asarray(REF['btran'][i])
    np.testing.assert_allclose(stress.stress,expected[:3],rtol=1e-13,atol=1e-14)
    np.testing.assert_allclose(stress.fractions,expected[3:15].reshape(3,4),rtol=1e-13,atol=1e-14)
    np.testing.assert_allclose(boundary.distribution.fractions,expected[15:19],rtol=1e-13,atol=1e-14)
    np.testing.assert_allclose(boundary.distribution.stress,expected[19],rtol=1e-13,atol=1e-14)
    np.testing.assert_allclose(boundary.cohort_stress,stress.stress[IDS],rtol=1e-14)
    source_g=expected[20:23];weights=source_g/source_g.sum() if source_g.sum()>0 else np.ones(3)/3
    np.testing.assert_allclose(boundary.pft_weights,weights,rtol=1e-14)
    use=consume_root_distribution(boundary.distribution,.00002)
    np.testing.assert_allclose(use.sink,boundary.distribution.fractions*.00002,atol=1e-18)
    if i==2:assert use.unmet_demand==.00002
    else:assert use.unmet_demand==0.


@pytest.mark.parametrize('mode,a,eps',[(1,.976,1e-6),(2,3.,1e-5),(3,7.,1e-5)])
def test_profile_parameter_gradients_and_masked_parameters(mode,a,eps):
    response=lambda x:source_root_profile(EDGES,x,1.,mode=mode).fractions
    f=jax.jit(response)
    np.testing.assert_allclose(jax.jit(jax.jacfwd(response))(a),(f(a+eps)-f(a-eps))/(2*eps),rtol=1e-6,atol=1e-8)
    out=source_root_profile(EDGES,jnp.array([a,jnp.nan]),jnp.array([1.,jnp.nan]),mode=mode,
        active_layers=jnp.array([2,-1]),active=jnp.array([True,False]))
    assert jnp.all(out.valid)
    np.testing.assert_array_equal(out.fractions[1],0.)
    assert not source_root_profile(EDGES,a,mode=mode,active_layers=0).valid


def test_mapping_batched_padding_and_source_equal_pft_fallback():
    values=jnp.arange(12.).reshape(3,4)
    mapped=map_pft(values,jnp.array([2,0,-1]),trailing_axes=1,active=jnp.array([[True,True,False],[True,False,False]]))
    assert mapped.values.shape==(2,3,4) and jnp.all(mapped.valid)
    np.testing.assert_array_equal(mapped.values[0,:2],values[jnp.array([2,0])])
    np.testing.assert_array_equal(mapped.values[:,2],0.)
    stress,_=stress_case(0)
    fallback=aggregate_pft_roots(stress,jnp.array([0,0]),jnp.zeros(2))
    np.testing.assert_allclose(fallback.pft_weights,jnp.ones(3)/3,atol=1e-14)
    invalid=aggregate_pft_roots(stress,jnp.array([0,9]),jnp.ones(2))
    assert not invalid.valid
    padded=stress._replace(stress=stress.stress.at[2].set(jnp.nan),
        fractions=stress.fractions.at[2].set(jnp.nan),valid=stress.valid.at[2].set(False))
    masked=aggregate_pft_roots(padded,jnp.array([0,1,-1]),jnp.array([1.,2.,jnp.nan]),
        active_pft=jnp.array([True,True,False]),active_cohort=jnp.array([True,True,False]))
    assert masked.valid and masked.cohort_stress[2]==0. and masked.pft_stress[2]==0.


def test_stress_and_conductance_gradients_do_not_double_weight_uptake():
    stress,g=stress_case(0)
    def response(gs):return aggregate_pft_roots(stress,IDS,gs).distribution.fractions
    eps=1e-5
    numeric=jnp.stack([(response(g+jnp.eye(4)[i]*eps)-response(g-jnp.eye(4)[i]*eps))/(2*eps)
        for i in range(4)],axis=-1)
    np.testing.assert_allclose(jax.jit(jax.jacrev(response))(g),numeric,rtol=1e-6,atol=1e-10)
    boundary=aggregate_pft_roots(stress,IDS,g)
    used=consume_root_distribution(boundary.distribution,.1)
    np.testing.assert_allclose(used.sink.sum(),.1,atol=1e-14)
    changed=stress._replace(stress=jnp.array([.1,.2,.3]))
    same=aggregate_pft_roots(changed,IDS,g)
    np.testing.assert_allclose(same.distribution.fractions,boundary.distribution.fractions,atol=1e-14)


def test_pft_soil_suction_gradient_matches_finite_differences():
    profiles_=profiles()
    def response(psi):
        stress=pft_root_stress(psi,jnp.array([298.,270.,280.,285.]),jnp.array([.2,.2,.1,.05]),
            jnp.full(4,.45),profiles_,jnp.array([-150000.,-80000.,-100000.]),jnp.array([-500.,-1000.,-500.]),
            effective_porosity=jnp.array([.45,.4,.3,.45]))
        boundary=aggregate_pft_roots(stress,IDS,jnp.array([2.,1.,3.,4.]))
        return jnp.concatenate((stress.stress,boundary.distribution.fractions))
    x=jnp.array([-100.,-2000.,-15000.,-50000.]);eps=.1
    numerical=jnp.stack([(response(x+jnp.eye(4)[i]*eps)-response(x-jnp.eye(4)[i]*eps))/(2*eps)
        for i in range(4)],axis=-1)
    np.testing.assert_allclose(jax.jit(jax.jacrev(response))(x),numerical,rtol=1e-7,atol=1e-12)
