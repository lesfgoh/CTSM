from dataclasses import replace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest

from gpu_ctsm.driver.forcing import ForcingPolicy,prepare_arrays,solar_cosine


def policy(**changes):
    return replace(ForcingPolicy('UTC',0.,'provided_declination',.45,.3,'constant',400.,410.,'zero'),**changes)


def fields(n=2):
    return dict(temperature=jnp.full(n,300.),pressure=jnp.full(n,100000.),specific_humidity=jnp.full(n,.015),
                wind=jnp.full(n,3.),height=jnp.full(n,30.),shortwave=jnp.array([500.,10.]),precipitation=jnp.ones(n)*.001)


def test_solar_geometry_clock_basis_and_shortwave_energy():
    time=jnp.array([12.*3600.,0.])
    p=policy()
    out=jax.jit(lambda values:prepare_arrays(time,values,0.,0.,p,declination=jnp.zeros(2)))(fields())
    assert np.all(out.valid)
    np.testing.assert_allclose(out.coszen,[1.,-1.],atol=1e-15)
    np.testing.assert_allclose(jnp.sum(out.direct_shortwave+out.diffuse_shortwave,axis=-1),[500.,0.])
    np.testing.assert_allclose(out.discarded_shortwave,[0.,10.])
    np.testing.assert_allclose(out.co2_partial_pressure,41.)
    assert np.all(out.density>1.)
    invalid=prepare_arrays(time,fields(),0.,0.,policy(night_shortwave='error'),declination=jnp.zeros(2))
    np.testing.assert_array_equal(invalid.valid,[True,False])
    kept = prepare_arrays(time, fields(), 0., 0., policy(night_shortwave='preserve'),
                          declination=jnp.zeros(2))
    assert np.all(kept.valid)
    np.testing.assert_allclose((kept.direct_shortwave + kept.diffuse_shortwave).sum(-1), [500., 10.])
    np.testing.assert_array_equal(kept.discarded_shortwave, 0.)
    # Equivalent UTC and local-standard timestamps describe identical solar angles.
    utc=solar_cosine(17.*3600.,9.153,-79.8461,p,declination=0.)
    local=solar_cosine(12.*3600.,9.153,-79.8461,policy(clock_basis='local_standard',utc_offset_hours=-5.),declination=0.)
    np.testing.assert_allclose(utc,local,atol=1e-15)


def test_explicit_radiation_policies_and_gradients():
    time=jnp.array([12.*3600.,0.])
    with pytest.raises(ValueError,match='requires'):
        prepare_arrays(time,fields(),0.,0.,policy(longwave='provided',longwave_constant=None),declination=jnp.zeros(2))
    with pytest.raises(ValueError,match='declination'):
        prepare_arrays(time,fields(),0.,0.,policy())
    with pytest.raises(ValueError,match='zero offset'):
        policy(utc_offset_hours=-5.)
    out=prepare_arrays(time,fields(),0.,0.,policy(solar_geometry='circular_365'))
    assert np.all(out.valid)
    grad=jax.grad(lambda solar:prepare_arrays(time,fields()|{'shortwave':jnp.array([solar,10.])},0.,0.,policy(),declination=jnp.zeros(2)).direct_shortwave.sum())(500.)
    np.testing.assert_allclose(grad,.7)


def test_clm4_offline_shortwave_uses_separate_band_polynomials():
    time = jnp.array([12. * 3600., 0.])
    selected = policy(visible_fraction=.5, diffuse_fraction=None,
                      shortwave_partition='clm4_offline')
    out = jax.jit(lambda f: prepare_arrays(
        time, f, 0., 0., selected, declination=jnp.zeros(2)))(fields())
    band = 250.
    fractions = np.array([
        .17639 + .00380 * band - 9.0039e-6 * band**2 + 8.1351e-9 * band**3,
        .29548 + .00504 * band - 1.4957e-5 * band**2 + 1.4881e-8 * band**3,
    ])
    np.testing.assert_allclose(out.direct_shortwave, [band * fractions, [0., 0.]])
    np.testing.assert_allclose(out.diffuse_shortwave, [band * (1. - fractions), [0., 0.]])
    np.testing.assert_array_equal(out.discarded_shortwave, [0., 10.])
