import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.io.snicar import read_snow_optics
from gpu_ctsm.radiation.snow_radiation import snow_radiation,radiation_tables

ROOT=Path(__file__).parents[1]
REFERENCE=json.loads((ROOT/'fixtures/snow_radiation_reference.json').read_text())


@pytest.fixture(scope='module')
def tables():
    path=ROOT/'data/model_reference/snicardata/snicar_optics_5bnd_c013122.nc'
    if not path.exists():pytest.skip('fetch pinned SNICAR assets')
    return radiation_tables(read_snow_optics(path,solar_spectrum='mid_latitude_winter',dust_optics='sahara',
        expected_sha256=REFERENCE['metadata']['optics_asset_sha256']))


def run(case,tables,**changes):
    inputs={k:(v if k=='shape' else jnp.asarray(v)) for k,v in case.items()
            if k!='expected'}
    inputs.update(tables=tables,minimum_radius=54.,active=jnp.ones(len(case['radius']),bool),
        total_snow=sum(case['ice'])+sum(case['liquid']),validity_policy='source')
    inputs.update(changes)
    return jax.jit(snow_radiation,static_argnames=('shape','validity_policy'))(**inputs)


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_combined_source_snow_radiation(case,tables):
    out=run(case,tables)
    assert out.valid
    for name,value in case['expected'].items():
        np.testing.assert_allclose(getattr(out,name),value,rtol=1e-10,atol=3e-12)
    np.testing.assert_allclose(out.energy_residual,0.,atol=1e-12)


def test_source_high_sza_physical_diagnostic(tables):
    case=REFERENCE['cases'][-1]
    source=run(case,tables)
    assert source.valid&~source.physical_valid
    assert source.absorption[0,0,1]<0
    strict=run(case,tables,validity_policy='strict')
    assert ~strict.valid&~strict.physical_valid
    np.testing.assert_array_equal(strict.absorption,source.absorption)


def test_no_snow_night_and_strict_threshold(tables):
    case=REFERENCE['cases'][0]
    for total,sun in ((0.,.7),(20.,-.1),(1e-30,.7)):
        out=run(case,tables,total_snow=total,coszen=sun,radius=jnp.full(2,jnp.nan),
            liquid=jnp.full(2,jnp.nan),ice=jnp.full(2,jnp.nan),
            aerosol_concentration=jnp.full((2,8),jnp.nan))
        assert out.valid
        assert jnp.all(out.albedo==0)&jnp.all(out.absorption==0)&~jnp.any(out.active)
    tiny=run(case,tables,total_snow=1e-31)
    np.testing.assert_array_equal(tiny.albedo,case['substrate_albedo'])
    assert tiny.valid&jnp.all(tiny.absorption==0)
    assert not run(case,tables,total_snow=-1.).valid


def test_unresolved_fresh_layer_and_padded_equivalence(tables):
    case=REFERENCE['cases'][0]
    unresolved=run(case,tables,active=jnp.zeros(2,bool),total_snow=.01,
        radius=jnp.full(2,jnp.nan),liquid=jnp.full(2,jnp.nan),ice=jnp.full(2,jnp.nan))
    resolved=run(case,tables,active=jnp.array([True,False]),total_snow=.01,
        radius=jnp.array([54.,jnp.nan]),liquid=jnp.array([0.,jnp.nan]),ice=jnp.array([.01,jnp.nan]))
    assert unresolved.valid&unresolved.unresolved
    np.testing.assert_allclose(unresolved.albedo,resolved.albedo,rtol=1e-13)
    np.testing.assert_allclose(unresolved.absorption,resolved.absorption,rtol=1e-13)
    assert jnp.all(unresolved.active==jnp.array([True,False]))


def test_conditional_gradient_through_full_snow_rt(tables):
    case=REFERENCE['cases'][4]
    def response(mass):return run(case,tables,ice=mass).albedo.sum()
    mass=jnp.array(case['ice'])
    grad=jax.grad(response)(mass)
    assert jnp.all(jnp.isfinite(grad))
    fd=(response(mass.at[0].add(1e-4))-response(mass.at[0].add(-1e-4)))/2e-4
    np.testing.assert_allclose(grad[0],fd,rtol=2e-5,atol=1e-10)
