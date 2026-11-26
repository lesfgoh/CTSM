import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.allometry import HeightParameters,LeafParameters,height_allometry
from gpu_ctsm.biogeophys.vegetation_geometry import CrownParameters,crown_area
from gpu_ctsm.biogeophys.crown_inverse import crown_area_inverse

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/crown_inverse_reference.json').read_text())


def parameters(case):
    hp=HeightParameters(*case['parameters'],case['cap'])
    lp=LeafParameters(1.,1.8,1.,1.,1.,.02,case['cap'])
    cp=CrownParameters(.2,.4,.2,.5,.1)
    return hp,lp,cp


def evaluate(case,area=None):
    hp,lp,cp=parameters(case)
    return crown_area_inverse(case['area'] if area is None else area,case['number'],case['guess'],
        hp,lp,cp,.3,case['reduction'],height_mode=case['height_mode'],leaf_mode=case['leaf_mode'])


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_all_crown_modes_and_native_size_solver_success_failure_match_compiled_source(case):
    out=jax.jit(lambda area:evaluate(case,area))(jnp.array(case['area']))
    assert bool(out.valid)==case['valid']
    if not case['valid']:return
    expected=case['expected']
    assert bool(out.source_unset)==bool(expected[3])
    if not out.source_unset:np.testing.assert_allclose(out.diameter,expected[1],rtol=3e-12,atol=1e-12)
    np.testing.assert_allclose(out.source_area,expected[2],rtol=1e-14)
    if not out.source_unset and case['reduction']==0.:
        hp,lp,cp=parameters(case)
        height=height_allometry(out.diameter,hp,mode=case['height_mode'])
        area=crown_area(out.diameter,height,lp,cp,.3,0.,leaf_mode=case['leaf_mode']).value*case['number']
        np.testing.assert_allclose(area,case['area'],rtol=1e-10)


@pytest.mark.parametrize('index',[0,3,9,15,17,19,21,23,25,26])
def test_crown_inverse_parameter_gradients_are_implicit_and_match_finite_differences(index):
    case=REFERENCE['cases'][index]
    assert case['valid'] and not case['expected'][3]
    value=lambda area:evaluate(case,area).diameter
    point=jnp.array(case['area']);epsilon=float(point)*1e-5
    derivative=jax.jit(jax.grad(value))(point)
    evaluate_jit=jax.jit(value)
    expected=(evaluate_jit(point+epsilon)-evaluate_jit(point-epsilon))/(2.*epsilon)
    np.testing.assert_allclose(derivative,expected,rtol=2e-7,atol=1e-10)
    assert derivative>0.


def test_batched_capped_root_and_inactive_payloads():
    case=REFERENCE['cases'][9];hp,lp,cp=parameters(case)
    def run(area,m):return crown_area_inverse(area,jnp.full(3,3.),jnp.ones(3),hp,lp,cp,
        .3,0.,height_mode=3,leaf_mode=4,active=m)
    areas=jnp.array([case['area'],case['area']*2.,jnp.nan])
    out=jax.jit(run)(areas,jnp.array([True,True,False]))
    assert jnp.all(out.valid) and out.diameter[2]==0.
    assert out.diameter[1]>out.diameter[0]


@pytest.mark.parametrize('height_mode',range(1,6))
def test_height_parameter_gradients_use_accepted_root_not_failed_bracket_proposals(height_mode):
    case=next(c for c in REFERENCE['cases'] if c['leaf_mode']==4 and
              c['height_mode']==height_mode and c['guess']==1. and c['valid'])
    hp,lp,cp=parameters(case)
    def value(p1):
        return crown_area_inverse(case['area'],case['number'],case['guess'],
            hp._replace(p1=p1),lp,cp,.3,0.,height_mode=height_mode,leaf_mode=4).diameter
    point=jnp.array(hp.p1);step=abs(float(point))*1e-5
    derivative=jax.jit(jax.grad(value))(point)
    forward=jax.jit(value)
    expected=(forward(point+step)-forward(point-step))/(2.*step)
    np.testing.assert_allclose(derivative,expected,rtol=2e-7,atol=1e-10)
    tangent=jax.jit(lambda p:jax.jvp(value,(p,),(jnp.ones_like(p),))[1])(point)
    np.testing.assert_allclose(tangent,derivative,rtol=1e-13)
