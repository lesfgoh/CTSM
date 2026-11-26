import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.patch_treefall import treefall_counts,treefall_area_rate,cap_daily_disturbance,treefall_impact_diagnostics
from gpu_ctsm.state.carbon import CohortCarbonPools

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/treefall_counts_reference.json').read_text())


def run(c,number=None,rate=None):
    n=jnp.array([c['number']]) if number is None else number
    r=jnp.array([c['rate']]) if rate is None else rate
    return treefall_counts(n,r,jnp.array([c['layer']]),jnp.array([bool(c['woody'])]),c['area'],c['donation'],
        c['fraction'],c['understory'],c['frequency'])


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_complete_native_treefall_survivorship_and_litter_dead_number(case):
    out=jax.jit(lambda n,r:run(case,n,r))(jnp.array([case['number']]),jnp.array([case['rate']]))
    expected=case['expected']
    np.testing.assert_allclose([out.remaining[0],out.copied[0],out.dead[0],out.impact_rate[0]],expected[:4],rtol=2e-15,atol=1e-15)
    residual=sum(expected[:3])-case['number']
    assert bool(out.valid)==(abs(residual)<1e-10)
    np.testing.assert_allclose(out.residual,residual,atol=2e-15)
    area,valid=treefall_area_rate(jnp.array([case['crown_area']]),jnp.array([case['rate']]),
        jnp.array([case['layer']]),jnp.array([bool(case['woody'])]),case['area'],case['fraction'],case['frequency'])
    assert valid
    np.testing.assert_allclose(area,expected[4],rtol=2e-15,atol=1e-20)
    # Reproductive stock is deliberately large: native total_c omits it.
    pools=CohortCarbonPools(jnp.array([[.1,.2]]),*(jnp.array([v]) for v in (.2,.1,.4,.5,99.)))
    impact=treefall_impact_diagnostics(out,pools,.7)
    assert bool(impact.valid)==bool(out.valid)
    np.testing.assert_allclose([impact.carbon_flux[0],impact.aboveground_flux[0]],expected[5:],rtol=3e-15,atol=1e-20)


@pytest.mark.parametrize('case',REFERENCE['caps'])
def test_native_joint_daily_cap_preserves_all_disturbance_and_luh_components(case):
    r=jnp.asarray(case['rates']);l=jnp.asarray(case['landuse'])
    out=jax.jit(cap_daily_disturbance)(r,l)
    assert out.valid
    np.testing.assert_allclose(jnp.concatenate((out.rates,out.landuse)),case['expected'],rtol=2e-15)
    assert jnp.sum(out.rates)+jnp.sum(out.landuse)<=.999+2e-16


def test_area_annual_cap_and_daily_death_cap_have_distinct_conditional_derivatives():
    case=REFERENCE['cases'][4]
    assert case['rate']==2.
    derivative=jax.jit(jax.grad(lambda r:run(case,rate=jnp.array([r])).dead[0]))(2.)
    np.testing.assert_allclose(derivative,case['number']*case['fraction']*case['frequency'],rtol=1e-15)
    area=lambda r:treefall_area_rate(jnp.array([2.]),jnp.array([r]),jnp.array([1]),
        jnp.array([True]),100.,case['fraction'],case['frequency'])[0]
    assert jax.jit(jax.grad(area))(2.)==0.
    n=jnp.array([case['number']])
    total=lambda n:jnp.sum(run(case,number=n).remaining+run(case,number=n).copied+run(case,number=n).dead)
    np.testing.assert_allclose(jax.jit(jax.grad(total))(n),1.,rtol=1e-15)


def test_high_rate_source_cap_mismatch_is_visible_not_silently_corrected():
    case=REFERENCE['cases'][6];out=run(case)
    assert not out.valid and out.residual[0]>0.
    np.testing.assert_allclose([out.remaining[0],out.dead[0]],[2.,10.],rtol=1e-15)


def test_inactive_nan_counts_and_area_are_masked_before_source_arithmetic():
    m=jnp.array([True,False])
    out=treefall_counts(jnp.array([10.,jnp.nan]),jnp.array([.1,jnp.nan]),jnp.array([2,0]),
        jnp.ones(2,bool),100.,20.,.8,.3,1./365.,active=m)
    assert out.valid and out.remaining[1]==0. and out.dead[1]==0.
    a,valid=treefall_area_rate(jnp.array([2.,jnp.nan]),jnp.array([.1,jnp.nan]),jnp.array([1,0]),
        jnp.ones(2,bool),100.,.8,1./365.,active=m)
    assert valid and jnp.isfinite(a)


@pytest.mark.parametrize('bad', [jnp.ones((2,1)),jnp.ones(3)])
def test_broadcasting_cannot_create_an_accidental_second_cohort_axis(bad):
    with pytest.raises(ValueError,match='explicit cohort axis'):
        treefall_counts(jnp.ones(2),bad,1,True,100.,20.,.8,.3,1./365.)
    with pytest.raises(ValueError,match='explicit cohort axis'):
        treefall_area_rate(jnp.ones(2),.1,bad,True,100.,.8,1./365.)


def test_invalid_active_layer_is_rejected_at_both_source_boundaries():
    for layer in (0.,1.5,jnp.nan):
        out=treefall_counts(jnp.ones(1),.1,layer,True,100.,20.,.8,.3,1./365.)
        _,valid=treefall_area_rate(jnp.ones(1),.1,layer,True,100.,.8,1./365.)
        assert not out.valid and not valid
