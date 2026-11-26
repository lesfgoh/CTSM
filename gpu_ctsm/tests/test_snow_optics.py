import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.io.snicar import read_snow_optics
from gpu_ctsm.radiation.snow_optics import mix_snow_optics,optical_tables

ROOT=Path(__file__).parents[1]
REFERENCE=json.loads((ROOT/'fixtures/snow_optics_reference.json').read_text())


@pytest.fixture(scope='module')
def tables():
    path=ROOT/'data/model_reference/snicardata/snicar_optics_5bnd_c013122.nc'
    if not path.exists():pytest.skip('fetch pinned SNICAR assets')
    data=read_snow_optics(path,solar_spectrum='mid_latitude_winter',dust_optics='sahara',
                          expected_sha256=REFERENCE['metadata']['optics_asset_sha256'])
    return optical_tables(data)


def run(case,tables,**changes):
    inputs={k:(v if k=='shape' else jnp.asarray(v)) for k,v in case.items() if k!='expected'}
    inputs.update(tables=tables)
    inputs.update(changes)
    return jax.jit(mix_snow_optics,static_argnames=('shape',))(**inputs)


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_source_optical_mixing(case,tables):
    out=run(case,tables)
    assert out.valid
    for name,expected in case['expected'].items():
        np.testing.assert_allclose(getattr(out,name),expected,rtol=4e-13,atol=3e-14)
    np.testing.assert_array_equal(out.rounded_radius,np.floor(np.array(case['radius'])+.5))


def test_aerosol_and_water_gradients(tables):
    case=REFERENCE['cases'][3]
    def response(water,aerosols):
        return run(case,tables,ice=water,aerosol_concentration=aerosols).tau.sum()
    water=jnp.array(case['ice']);aerosols=jnp.array(case['aerosol_concentration'])
    dw,da=jax.grad(response,argnums=(0,1))(water,aerosols)
    assert jnp.all(jnp.isfinite(dw))&jnp.all(jnp.isfinite(da))
    np.testing.assert_allclose(dw[0],(response(water.at[0].add(1e-4),aerosols)-
                                     response(water.at[0].add(-1e-4),aerosols))/2e-4,rtol=1e-9)
    # OC remains externally mixed even when both BC/dust options are enabled.
    np.testing.assert_allclose(da[0,2],(response(water,aerosols.at[0,2].add(1e-9))-
                                       response(water,aerosols.at[0,2].add(-1e-9)))/2e-9,rtol=1e-7)
    def ssa_response(a):return run(case,tables,aerosol_concentration=a).ice_ssa.sum()
    grad=jax.grad(ssa_response)(aerosols)
    assert jnp.all(jnp.isfinite(grad))
    for species in (0,4):
        fd=(ssa_response(aerosols.at[0,species].add(1e-10))-
            ssa_response(aerosols.at[0,species].add(-1e-10)))/2e-10
        np.testing.assert_allclose(grad[0,species],fd,rtol=2e-6)
    assert jnp.all(jax.grad(lambda r:run(case,tables,radius=r).omega.sum())(jnp.array(case['radius']))==0)


def test_padding_batching_and_failure_domains(tables):
    case=REFERENCE['cases'][7]
    def padded(r):
        return run(case,tables,radius=r,active=jnp.array([True,False]),
            liquid=jnp.array([.1,jnp.nan]),ice=jnp.array([9.9,jnp.nan]),
            aerosol_concentration=jnp.array([case['aerosol_concentration'][0],[jnp.nan]*8]))
    out=padded(jnp.array([100.5,jnp.nan]))
    assert out.valid
    assert jnp.all(out.tau[1]==0)
    np.testing.assert_allclose(out.tau[0],run(case,tables).tau[0],rtol=1e-14)
    values=jax.vmap(padded)(jnp.array([[100.5,jnp.nan],[200.,jnp.nan]]))
    assert jnp.all(values.valid)
    assert not run(case,tables,radius=jnp.array([29.,200.])).valid
    assert not run(case,tables,aerosol_concentration=-jnp.ones((2,8))).valid
    assert not run(case,tables,active=jnp.array([False,True])).valid
    assert not run(case,tables,shape_factor=-.5).valid
    with pytest.raises(ValueError,match='shape'):
        run(case,tables,shape='guessed')


def test_constants_track_pinned_source():
    from hashlib import sha256
    from gpu_ctsm.radiation import _snicar_constants as constants
    source=ROOT.parent/'src/biogeophys/SnowSnicarMod.F90'
    if not source.exists():pytest.skip('Fortran source checkout unavailable')
    assert sha256(source.read_bytes()).hexdigest()==constants.SOURCE_SHA256
    assert constants.SOURCE_SHA256==REFERENCE['metadata']['source_sha256']
