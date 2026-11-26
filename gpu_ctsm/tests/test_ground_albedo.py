import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.ground_albedo import soil_albedo,ground_albedo,ground_shortwave,cold_ground_albedo
from gpu_ctsm.driver.radiation_clock import albedo_schedule,cold_radiation_clock,update_radiation_clock
from test_radiation import inputs
from gpu_ctsm.radiation import norman_radiation

REF=json.loads((Path(__file__).parents[1]/'fixtures/ground_optics_reference.json').read_text())


@pytest.mark.parametrize('case',REF['cases'])
def test_compiled_source_ground_albedo_and_transmitted_absorption(case):
    soil=soil_albedo(case['water'],case['color'],classes=case['classes'])
    g=ground_albedo(soil.value,soil.value,jnp.array([.8,.5]),jnp.array([.75,.45]),case['snow_fraction'],
        resolved_snow=case['resolved'],subgrid_fluxes=case['subgrid'])
    response=norman_radiation(inputs())._replace(ground_direct=jnp.array([[.6,.6],[0.,0.]]),
        ground_diffuse=jnp.array([[.1,.1],[.7,.7]]))
    sw=ground_shortwave(g,jnp.array([200.,150.]),jnp.array([60.,80.]),radiation=response)
    assert soil.valid and g.valid and sw.valid
    actual=jnp.concatenate((soil.value,g.direct,g.diffuse,sw.absorbed[:2],jnp.atleast_1d(sw.mean_absorbed)))
    np.testing.assert_allclose(actual,case['expected'],rtol=1e-13,atol=1e-12)
    assert sw.absorbed[2]==sw.absorbed[0]  # ordinary-soil pond area uses soil optics


@pytest.mark.parametrize('case',REF['schedules'])
def test_compiled_source_nuopc_schedule(case):
    out=jax.jit(albedo_schedule)(case['nstep'],case['nextsw_cday'],case['caldayp1'])
    assert out.valid and bool(out.doalb)==case['doalb']
    if case['nstep']==1:assert not albedo_schedule(1,case['nextsw_cday'],case['caldayp1'],coupler='lilac').doalb


def test_batched_soil_and_snow_moisture_gradients_and_invalid_inputs():
    water=jnp.array([.1,.2,.3]);color=jnp.array([1,8,20])
    out=jax.jit(soil_albedo)(water,color)
    assert jnp.all(out.valid)
    np.testing.assert_allclose(jax.jacfwd(lambda w:soil_albedo(w,color).value)(water)[0,:,0],[-.4,-.4],rtol=1e-13)
    soil=soil_albedo(.1,10)
    f=lambda snow:jnp.sum(ground_albedo(soil.value,soil.value,jnp.array([.8,.5]),jnp.array([.75,.45]),snow).direct)
    np.testing.assert_allclose(jax.grad(f)(.4),(f(.40001)-f(.39999))/.00002,rtol=1e-10)
    batch=ground_albedo(soil.value,soil.value,jnp.array([.8,.5]),jnp.array([.75,.45]),jnp.array([0.,.5,1.]))
    assert batch.direct.shape==(3,2) and jnp.all(batch.valid)
    assert not soil_albedo(.2,0).valid and not soil_albedo(-.1,1).valid
    assert not ground_albedo(soil.value,soil.value,jnp.ones(2),jnp.ones(2),1.1).valid
    with pytest.raises(ValueError,match='integer'):soil_albedo(.2,1.)
    assert not albedo_schedule(0,1.,1.).valid
    assert not albedo_schedule(1,jnp.nan,1.).valid


def test_ground_optical_clock_cold_hold_and_update_are_atomic():
    x=inputs();soil=soil_albedo(.1,10)
    ground=ground_albedo(soil.value,soil.value,jnp.array([.8,.5]),jnp.array([.75,.45]),.4)
    clock=cold_radiation_clock(x,ground=ground)
    np.testing.assert_array_equal(clock.ground.soil_direct,.2)
    np.testing.assert_array_equal(clock.ground.snow_direct,.6)
    candidate=x._replace(ground_albedo_direct=ground.direct,ground_albedo_diffuse=ground.diffuse)
    first=update_radiation_clock(clock,candidate,False,ground=ground)
    assert first.valid and first.updated and first.state.ground.snow_fraction==0.
    update=update_radiation_clock(first.state,candidate,True,ground=ground)
    assert update.valid and update.updated
    np.testing.assert_allclose(update.state.ground.direct,ground.direct,rtol=0.,atol=0.)
    rejected=update_radiation_clock(update.state,candidate._replace(ground_albedo_direct=jnp.zeros(2)),True,ground=ground)
    assert not rejected.valid
    jax.tree.map(np.testing.assert_array_equal,rejected.state,update.state)


def test_resolved_tiles_close_optical_mean_with_pond_and_bare_limits():
    s=soil_albedo(.1,10)
    g=ground_albedo(s.value,s.value,jnp.array([.8,.5]),jnp.array([.75,.45]),.4)
    sw=ground_shortwave(g,jnp.array([200.,150.]),jnp.array([60.,80.]))
    np.testing.assert_allclose(jnp.dot(jnp.array([.3,.4,.3]),sw.absorbed),sw.mean_absorbed,rtol=1e-13)
    common=ground_shortwave(g._replace(resolved_snow=jnp.asarray(False)),jnp.array([200.,150.]),jnp.array([60.,80.]))
    np.testing.assert_allclose(common.absorbed,jnp.full(3,common.mean_absorbed),rtol=1e-13)


def test_zero_cached_cover_retains_snow_history_for_new_resolved_snow():
    # SurfaceAlbedoMod writes zero snow history for no-snow/night records.
    # SurfaceRadiation subsequently uses that cached history for snow tiles.
    soil=jnp.array([.2,.3]);history=jnp.zeros(2)
    cached=ground_albedo(soil,soil,history,history,0.,resolved_snow=False)
    np.testing.assert_array_equal(cached.snow_direct,history)
    current=cached._replace(resolved_snow=jnp.asarray(True))
    out=jax.jit(ground_shortwave)(current,jnp.array([100.,80.]),jnp.array([30.,20.]))
    assert out.valid
    np.testing.assert_allclose(out.absorbed[1],230.,rtol=1e-13)
    np.testing.assert_allclose(out.mean_absorbed,174.,rtol=1e-13)
    padded=ground_albedo(soil,soil,jnp.full(2,jnp.nan),jnp.full(2,jnp.nan),0.)
    assert padded.valid
    np.testing.assert_array_equal(padded.snow_direct,soil)
    assert not ground_albedo(soil,soil,jnp.full(2,1.1),history,0.).valid
