import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.snow_grain import GrainParameters,GrainFits,age_snow_grains,fresh_snow_radius
from gpu_ctsm.io.snicar import read_snow_aging

ROOT=Path(__file__).parents[1]
REFERENCE=json.loads((ROOT/'fixtures/snow_grain_reference.json').read_text())
PARAMS=GrainParameters(**REFERENCE['parameters'])


@pytest.fixture
def fits():
    path=ROOT/'data/model_reference/snicardata/snicar_drdt_bst_fit_60_c070416.nc'
    if not path.exists():pytest.skip('fetch pinned SNICAR assets')
    data=read_snow_aging(path,expected_sha256=REFERENCE['metadata']['aging_asset_sha256'])
    return GrainFits(*map(jnp.asarray,(data.tau,data.kappa,data.drdt0)))


def run(case,fits,**changes):
    inputs={k:jnp.asarray(v) for k,v in case.items() if k!='expected'}
    inputs.update(active=jnp.ones_like(inputs['radius'],dtype=bool),fits=fits,params=PARAMS)
    inputs.update(changes)
    return jax.jit(age_snow_grains)(**inputs)


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_compiled_source_aging(case,fits):
    out=run(case,fits)
    assert out.valid
    for name in ('radius','temperature_gradient'):
        np.testing.assert_allclose(getattr(out,name),case['expected'][name],rtol=3e-13,atol=1e-12)


def test_padded_batches_gradients_and_lookup_ties(fits):
    case=REFERENCE['cases'][0]
    def radius_update(r):
        return run(case,fits,radius=jnp.array([r,jnp.nan]),temperature=jnp.array([225.5,jnp.nan]),
            thickness=jnp.array([.1,jnp.nan]),liquid=jnp.array([0.,jnp.nan]),
            ice=jnp.array([20.,jnp.nan]),refreeze_rate=jnp.array([0.,jnp.nan]),
            active=jnp.array([True,False]))
    out=radius_update(100.)
    assert out.valid
    assert out.lookup_indices[0,2]==1  # 0.5 rounds away from zero, unlike rint
    assert out.radius[1]==0
    grad=jax.grad(lambda r:radius_update(r).radius[0])(100.)
    finite=(radius_update(100.0001).radius[0]-radius_update(99.9999).radius[0])/.0002
    np.testing.assert_allclose(grad,finite,rtol=1e-7)
    batched=jax.vmap(lambda r:radius_update(r).radius)(jnp.array([80.,100.]))
    assert batched.shape==(2,2)
    assert jnp.all(jnp.isfinite(batched))


def test_unresolved_snow_fresh_ramp_and_invalid_layers(fits):
    case=REFERENCE['cases'][0]
    out=run(case,fits,active=jnp.array([False]),radius=jnp.array([jnp.nan]),
            temperature=jnp.array([jnp.nan]),thickness=jnp.array([jnp.nan]),
            liquid=jnp.array([jnp.nan]),ice=jnp.array([jnp.nan]),
            refreeze_rate=jnp.array([jnp.nan]),unresolved_snow=.01,
            previous_unresolved_radius=200.,air_temperature=280.)
    assert out.valid
    assert out.unresolved_radius==PARAMS.minimum
    np.testing.assert_allclose(fresh_snow_radius(jnp.array([230.,258.15,280.]),PARAMS),[54.,77.,100.])
    assert not run(case,fits,ice=jnp.array([0.])).valid
    assert not run(case,fits,snow_fraction=0.).valid
    assert not run(case,fits,dt=-1.).valid
