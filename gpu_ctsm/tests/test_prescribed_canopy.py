import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from gpu_ctsm.biogeophys.canopy import CohortFluxes, reduce_cohorts_to_patch
from gpu_ctsm.biogeophys.leaf import velocity_to_molar_conductance
from gpu_ctsm.driver.prescribed_canopy import solve_prescribed_canopy
from test_photosynthesis import leaf_inputs
from test_canopy_profiles import profile


def test_patch_normalization_and_density_units():
    cohorts = CohortFluxes(jnp.array([.004,.002]),jnp.array([2.,3.]),
                          jnp.array([.2,.3]),jnp.zeros(2),jnp.array([1.,.5]))
    out = jax.jit(reduce_cohorts_to_patch)(cohorts,jnp.array([.1,.2]),50.,101325.,298.15)
    assert out.valid
    np.testing.assert_allclose(out.leaf_gpp,.8)
    np.testing.assert_allclose(out.leaf_dark_respiration,.08)
    np.testing.assert_allclose(out.exposed_lai,1.5)
    np.testing.assert_allclose(out.stomatal_resistance,200.)
    np.testing.assert_allclose(out.stomatal_conductance,velocity_to_molar_conductance(101325.,298.15)/200.)


def test_empty_patch_and_invalid_resistance():
    empty = CohortFluxes(*(jnp.full(2,jnp.nan) for _ in range(5)))
    out = reduce_cohorts_to_patch(empty,jnp.zeros(2),50.,101325.,298.15,active=False)
    assert out.valid
    np.testing.assert_allclose(out.leaf_gpp,0.)
    np.testing.assert_allclose(out.stomatal_resistance,2e8)
    invalid = CohortFluxes(jnp.array([1.]),jnp.array([1.]),jnp.array([1.]),jnp.array([0.]),jnp.array([1.]))
    assert not reduce_cohorts_to_patch(invalid,jnp.array([1.]),50.,101325.,298.15).valid
    nonfinite = invalid._replace(conductance_leaf_area=jnp.array([jnp.nan]))
    assert not reduce_cohorts_to_patch(nonfinite,jnp.array([1.]),50.,101325.,298.15).valid


def evaluate(vcmax=50., **options):
    profiles = profile(total_lai=jnp.array([[.5,1.,.25],[.4,.6,0.]]),
                       lai_above=0., leaf_temperature=298.15, vcmax25top=vcmax)
    r = profiles.rates
    inputs = leaf_inputs(par=jnp.array([[[900.,200.],[600.,150.],[300.,100.]],
                                       [[800.,200.],[500.,100.],[jnp.nan,jnp.nan]]]))._replace(
        vcmax=r.vcmax[...,None], jmax=r.jmax[...,None], kp=r.kp[...,None],
        gs0=r.gs0[...,None], gs1=r.gs1[...,None], gs2=r.gs2[...,None],
        lmr=profiles.respiration[...,None],
        gb=velocity_to_molar_conductance(101325.,298.15)/50.)
    return solve_prescribed_canopy(inputs,jnp.full((2,3),.4),
        jnp.array([[[.2,.3],[.4,.6],[.1,.15]],[[.16,.24],[.24,.36],[jnp.nan,jnp.nan]]]),
        jnp.array([[.5,1.,.25],[.4,.6,jnp.nan]]),profiles.respiration,
        jnp.array([.4,.3]),jnp.array([.02,.03]),50.,101325.,298.15,
        active=jnp.array([[True]*3,[True,True,False]]),**options)


def test_prescribed_canopy_composition_and_gradient():
    out = jax.jit(evaluate)()
    assert out.converged
    np.testing.assert_allclose(out.patch.leaf_gpp, jnp.sum(out.cohorts.gpp*jnp.array([.02,.03])))
    np.testing.assert_allclose(out.patch.exposed_lai, .4*1.75+.3)
    grad = jax.jit(jax.grad(lambda v: evaluate(v).patch.leaf_gpp))(50.)
    fd = (evaluate(50.001).patch.leaf_gpp-evaluate(49.999).patch.leaf_gpp)/.002
    assert grad > 0.
    np.testing.assert_allclose(grad,fd,rtol=1e-5,atol=1e-14)
    assert not evaluate(mapping_valid=jnp.array([True,False])).converged
    assert not evaluate(tolerance_pa=-1.).converged


def test_batched_prescribed_canopy():
    outputs = jax.jit(jax.vmap(evaluate))(jnp.array([40.,50.,60.]))
    assert outputs.patch.leaf_gpp.shape == (3,)
    assert np.all(outputs.converged)
    assert np.all(np.diff(outputs.patch.leaf_gpp) > 0.)
