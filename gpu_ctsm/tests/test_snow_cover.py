import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.snow_cover import SnowCoverParameters,update_snow_cover,melt_fraction
from gpu_ctsm.biogeophys.surface_fractions import surface_fractions
from gpu_ctsm.state.snow_cover import SnowCoverState
PARAMS=SnowCoverParameters(.1,2.,100.)
STATE=SnowCoverState(.6,.6,.2,50.)
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/snow_cover_reference.json').read_text())

@pytest.mark.parametrize('case,swe,melt,new,history',[
    (0,0.,0.,5.,0.),(1,20.,0.,3.,50.),(2,20.,1.,0.,50.),
    (3,20.,1.,3.,50.),(4,0.,0.,0.,50.),(5,20.,1.,0.,10.)])
def test_compiled_source_history_and_covered_depth(case,swe,melt,new,history):
    out=jax.jit(update_snow_cover)(STATE._replace(integrated_snow=history),swe,melt,new,100.,PARAMS)
    assert out.valid
    np.testing.assert_allclose(out.state,REFERENCE['cases'][case],rtol=1e-13,atol=1e-13)


def test_accumulation_melt_history_gradient_and_pond_overlap():
    def history(amount):
        first=update_snow_cover(SnowCoverState(0.,0.,0.,0.),0.,0.,amount,100.,PARAMS)
        second=update_snow_cover(first.state,amount*.7,1.,0.,100.,PARAMS)
        return second.state.albedo_fraction,first.valid&second.valid
    f=jax.jit(history)
    assert f(5.)[1]
    eps=1e-4
    np.testing.assert_allclose(jax.jit(jax.grad(lambda x:history(x)[0]))(5.),
        (f(5.+eps)[0]-f(5.-eps)[0])/(2*eps),rtol=1e-7)
    batched=jax.jit(update_snow_cover)(STATE,jnp.array([20.,20.]),jnp.array([0.,1.]),jnp.array([3.,0.]),100.,PARAMS)
    assert np.all(batched.valid)
    fractions=surface_fractions(100.,.05,20.+jnp.array([3.,0.]),batched.state.albedo_fraction,
        batched.state.flux_fraction,1800.)
    assert np.all(fractions.valid)
    np.testing.assert_allclose(fractions.pond+fractions.snow_flux+fractions.bare_flux,1.,atol=1e-14)


def test_clipped_melt_endpoint_and_invalid_history():
    value,valid=melt_fraction(20.,10.,2.,100.)
    assert valid and value==1.
    assert jax.grad(lambda n:melt_fraction(20.,10.,n,100.)[0])(2.)==0.
    assert not update_snow_cover(STATE._replace(integrated_snow=0.),20.,1.,0.,100.,PARAMS).valid
    assert not update_snow_cover(STATE,20.,0.,3.,0.,PARAMS).valid
    full=update_snow_cover(STATE,20.,0.,3.,100.,PARAMS,subgrid_fluxes=False)
    assert full.valid and full.state.flux_fraction==1.


def test_full_cover_accumulation_has_finite_selected_branch_gradient():
    f=lambda snow:update_snow_cover(STATE,20.,0.,snow,100.,PARAMS).state.integrated_snow
    assert jnp.isfinite(jax.jit(jax.grad(f))(1000.))
    np.testing.assert_allclose(jax.grad(f)(1000.),2.,atol=1e-13)
    cover=lambda snow:update_snow_cover(STATE,20.,0.,snow,100.,PARAMS).state.albedo_fraction
    assert jax.grad(cover)(1000.)==0.


def test_history_cap_masks_singular_inverse_without_losing_new_snow_addition():
    params=PARAMS._replace(melt_exponent=1e12)
    f=lambda new:update_snow_cover(STATE,20.,0.,new,100.,params).state.integrated_snow
    out=update_snow_cover(STATE,20.,0.,1.,100.,params)
    assert out.valid and out.state.integrated_snow==1e8+1.
    assert jax.jit(jax.grad(f))(1.)==1.
