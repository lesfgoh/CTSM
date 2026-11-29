import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from gpu_ctsm.radiation import NormanInputs, apply_shortwave, norman_radiation

CASES = json.loads((Path(__file__).parents[1] / 'fixtures/radiation_reference.json').read_text())['cases']
SOLVE = jax.jit(norman_radiation)


def inputs(case=0):
    return NormanInputs(**{k:jnp.asarray(v) for k,v in CASES[case]['inputs'].items()})


@pytest.mark.parametrize('case',range(len(CASES)),ids=[c['name'] for c in CASES])
def test_compiled_fortran_radiation(case):
    out = SOLVE(inputs(case))
    assert bool(out.valid)==CASES[case].get('expected_valid',True)
    for name,expected in CASES[case]['expected'].items():
        actual = out.raw_budget_error[1] if name=='diffuse_budget_error' else getattr(out,name)
        np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=1e-13,err_msg=name)
    assert np.all(out.converged)
    assert np.all(out.iterations<=50)
    np.testing.assert_allclose(out.albedo+out.canopy_absorption+out.ground_absorption,1.,atol=1e-9,rtol=0.)


def test_buried_bin_source_negative_absorption_remains_rejected():
    case=next(i for i,c in enumerate(CASES) if c['name']=='buried_lower_bin')
    source=np.array(CASES[case]['expected']['leaf_absorption'])
    assert np.min(source)<-1e-5
    out=SOLVE(inputs(case))
    assert np.all(out.converged) and not out.valid
    flux=apply_shortwave(inputs(case),out,jnp.array([250.,200.]),jnp.array([80.,100.]))
    assert not flux.valid


def test_albedo_repair_exposes_raw_conservation_error():
    out = SOLVE(inputs(1))
    # Tapered columns trigger the original residual-to-albedo correction.
    assert np.any(np.abs(out.albedo_correction)>1e-9)
    np.testing.assert_allclose(out.raw_budget_error,out.albedo_correction,atol=1e-9,rtol=0.)
    flux = apply_shortwave(inputs(1),out,jnp.array([250.,200.]),jnp.array([80.,100.]))
    assert flux.valid
    np.testing.assert_allclose(flux.budget_error,0.,atol=1e-6)
    assert np.any(np.abs(flux.raw_budget_error)>1e-3)
    np.testing.assert_allclose(jnp.sum(flux.absorbed_par),
        250.*jnp.sum(out.leaf_absorption[...,0,:])+80.*jnp.sum(out.leaf_absorption[...,1,:]),rtol=1e-14)


def test_radiation_gradients_lai_and_optics():
    x = inputs()
    def objective(lai):
        return norman_radiation(x._replace(exposed_lai=lai)).canopy_absorption[0,0]
    gradient = jax.jit(jax.grad(objective))(x.exposed_lai)
    eps=1e-5
    fd = (SOLVE(x._replace(exposed_lai=x.exposed_lai.at[0,0,0].add(eps))).canopy_absorption[0,0]
          -SOLVE(x._replace(exposed_lai=x.exposed_lai.at[0,0,0].add(-eps))).canopy_absorption[0,0])/(2*eps)
    np.testing.assert_allclose(gradient[0,0,0],fd,rtol=1e-7)
    assert np.all(np.isfinite(gradient))
    def optics(rho):
        return norman_radiation(x._replace(leaf_reflectance=rho)).albedo[0,0]
    gradient=jax.jit(jax.grad(optics))(x.leaf_reflectance)
    fd = (SOLVE(x._replace(leaf_reflectance=x.leaf_reflectance.at[0,0].add(eps))).albedo[0,0]
          -SOLVE(x._replace(leaf_reflectance=x.leaf_reflectance.at[0,0].add(-eps))).albedo[0,0])/(2*eps)
    np.testing.assert_allclose(gradient[0,0],fd,rtol=1e-7)


def test_nan_padding_and_gradients():
    x=inputs(5)
    counted=jnp.arange(3)<x.nrad[...,None]
    occupied=x.nrad[0]>0
    padded=x._replace(exposed_lai=jnp.where(counted,x.exposed_lai,jnp.nan),
        exposed_sai=jnp.where(counted,x.exposed_sai,jnp.nan),
        canopy_area=jnp.where(counted,x.canopy_area,jnp.nan),
        leaf_reflectance=jnp.where(occupied[:,None],x.leaf_reflectance,jnp.nan),
        stem_reflectance=jnp.where(occupied[:,None],x.stem_reflectance,jnp.nan),
        leaf_transmittance=jnp.where(occupied[:,None],x.leaf_transmittance,jnp.nan),
        stem_transmittance=jnp.where(occupied[:,None],x.stem_transmittance,jnp.nan),
        orientation=jnp.where(occupied,x.orientation,jnp.nan),
        clumping=jnp.where(occupied,x.clumping,jnp.nan))
    out=SOLVE(padded)
    assert out.valid
    np.testing.assert_allclose(out.albedo,SOLVE(x).albedo,rtol=1e-14)
    grad=jax.jit(jax.grad(lambda lai: norman_radiation(padded._replace(exposed_lai=lai)).canopy_absorption.sum()))(padded.exposed_lai)
    assert np.all(np.isfinite(grad))
    np.testing.assert_array_equal(grad[~counted],0.)


def test_batched_night_and_bare_ground():
    x=inputs()
    batch=x._replace(coszen=jnp.array([.7,0.,-.3]))
    out=SOLVE(batch)
    assert out.albedo.shape==(3,2,2)
    assert np.all(out.valid)
    np.testing.assert_array_equal(out.albedo[1:],1.)
    np.testing.assert_array_equal(out.leaf_absorption[1:],0.)
    np.testing.assert_array_equal(out.sunlit_fraction[1:],0.)
    night_flux=apply_shortwave(batch,out,jnp.array([[250.,200.],[0.,0.],[0.,0.]]),jnp.zeros((3,2)))
    assert np.all(night_flux.valid)
    np.testing.assert_array_equal(night_flux.absorbed_par[1:],0.)
    dark = x._replace(coszen=0.)
    direct = jnp.array([12., 8.])
    diffuse = jnp.array([3., 7.])
    dark_flux = apply_shortwave(dark, SOLVE(dark), direct, diffuse)
    # CTSM SurfaceRadiation reflects incident forcing if land optics are dark.
    np.testing.assert_array_equal(dark_flux.reflected, direct + diffuse)
    np.testing.assert_array_equal(dark_flux.canopy_absorbed, 0.)
    np.testing.assert_array_equal(dark_flux.ground_absorbed, 0.)
    np.testing.assert_array_equal(dark_flux.budget_error, 0.)
    assert dark_flux.valid
    bare=x._replace(nrad=jnp.zeros_like(x.nrad),exposed_lai=jnp.full_like(x.exposed_lai,jnp.nan),
                    canopy_area=jnp.full_like(x.canopy_area,jnp.nan))
    b=SOLVE(bare)
    assert b.valid
    np.testing.assert_allclose(b.albedo,jnp.stack((x.ground_albedo_direct,x.ground_albedo_diffuse)))
    np.testing.assert_allclose(b.albedo+b.ground_absorption,1.)
    np.testing.assert_array_equal(b.leaf_absorption,0.)


def test_reject_invalid_geometry_and_forcing():
    x=inputs()
    assert not SOLVE(x._replace(nrad=x.nrad.at[0,0].set(4))).valid
    assert not SOLVE(x._replace(canopy_area=x.canopy_area.at[0,0,1].set(.7))).valid
    assert not SOLVE(x._replace(leaf_reflectance=jnp.ones_like(x.leaf_reflectance))).valid
    with pytest.raises(ValueError,match='integer'):
        SOLVE(x._replace(nrad=x.nrad.astype(float)))
    with pytest.raises(ValueError,match='physical shape'):
        SOLVE(x._replace(leaf_reflectance=jnp.ones((2,3))))
    out=SOLVE(x)
    assert not apply_shortwave(x,out,jnp.array([-1.,200.]),jnp.zeros(2)).valid
    with pytest.raises(ValueError,match='band'):
        apply_shortwave(x,out,jnp.ones(3),jnp.zeros(2))


def test_failed_iteration_is_flagged():
    x=inputs()._replace(exposed_lai=inputs().exposed_lai*4.,
        leaf_reflectance=jnp.full((2,2),.499),leaf_transmittance=jnp.full((2,2),.499),
        stem_reflectance=jnp.full((2,2),.499),stem_transmittance=jnp.full((2,2),.499),
        ground_albedo_direct=jnp.full(2,.99),ground_albedo_diffuse=jnp.full(2,.99))
    out=SOLVE(x)
    assert not out.valid
    assert not np.all(out.converged)
    assert np.any(out.iterations==50)


def test_solar_geometry_gradient_is_finite_at_zenith():
    x=inputs()
    def objective(coszen):
        return norman_radiation(x._replace(coszen=coszen)).canopy_absorption[0,0]
    derivative=jax.jit(jax.grad(objective))
    assert np.isfinite(derivative(1.))
    eps=1e-5
    fd=(SOLVE(x._replace(coszen=.7+eps)).canopy_absorption[0,0]
        -SOLVE(x._replace(coszen=.7-eps)).canopy_absorption[0,0])/(2*eps)
    np.testing.assert_allclose(derivative(.7),fd,rtol=1e-7)
