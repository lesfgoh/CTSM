"""Source optical phase, snow fractions and transactional host memory."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_vegetation_canopy import example,TRAITS,ENV
from test_surface_hydrology import INTERCEPTION,REFERENCE
from gpu_ctsm.state.hydrology import CanopyWater
from gpu_ctsm.biogeophys.canopy_hydrology import canopy_wet_fractions,intercept_precipitation
from gpu_ctsm.driver.vegetation_canopy import prepare_vegetation_radiation,vegetation_physiology
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock,update_radiation_clock
from gpu_ctsm.radiation import norman_radiation
from test_radiation import CASES as RADIATION_CASES,inputs as radiation_inputs

WET_CASES=json.loads((Path(__file__).parents[1]/'fixtures/canopy_wet_reference.json').read_text())['cases']


def prepare(clock=None,*,state=example.INITIAL,canopy_snow=0.,env=ENV,validity_policy='strict'):
    return prepare_vegetation_radiation(state,example.DENSITY,example.ALL,example.CROWN,
        example.AREA,.5,example.WIDTHS,example.OPTICS,TRAITS,env,height_mode=3,leaf_mode=2,
        canopy_snow=canopy_snow,radiation_clock=clock,validity_policy=validity_policy)


def test_compiled_source_wet_fractions_and_column_conversion():
    # The interception fixture records source stores and its subsequent BulkDiag_FracWet.
    for row in REFERENCE['interception']:
        state=CanopyWater(row[0],row[1])
        diag=canopy_wet_fractions(state,1.5,.3,INTERCEPTION)
        assert diag.valid
        np.testing.assert_allclose(diag[:3],row[8:11],rtol=1e-12,atol=1e-13)
        col=canopy_wet_fractions(CanopyWater(.27*row[0],.27*row[1]),1.5,.3,INTERCEPTION,canopy_fraction=.27)
        np.testing.assert_allclose(col[:3],diag[:3],rtol=1e-13,atol=1e-13)
    assert not canopy_wet_fractions(CanopyWater(0.,0.),0.,0.,INTERCEPTION).valid
    assert not canopy_wet_fractions(CanopyWater(0.,.1),1.,0.,INTERCEPTION,canopy_fraction=0.).valid
    hidden=canopy_wet_fractions(CanopyWater(jnp.nan,jnp.nan),jnp.nan,jnp.nan,INTERCEPTION,exposed=False)
    assert hidden.valid
    np.testing.assert_array_equal(hidden[:3],0.)
    retained=canopy_wet_fractions(CanopyWater(jnp.nan,jnp.nan),jnp.nan,jnp.nan,INTERCEPTION,
        exposed=False,previous_snow_cover=.6)
    np.testing.assert_allclose(retained[:3],[0.,0.,.6],rtol=0.,atol=0.)
    assert retained.valid
    interception=intercept_precipitation(CanopyWater(.02,.03),0.,0.,270.,2.,0.,0.,
        900.,INTERCEPTION,exposed=False,previous_snow_cover=.6)
    assert interception.valid and interception.snow_cover_fraction==.6


@pytest.mark.parametrize('case',WET_CASES)
def test_compiled_source_wet_diagnostic_with_previous_snow_cover(case):
    out=canopy_wet_fractions(CanopyWater(case['liquid'],case['snow']),case['lai'],case['sai'],
        INTERCEPTION,exposed=case['exposed'],previous_snow_cover=case['previous'])
    assert out.valid
    np.testing.assert_allclose(out[:3],case['expected'],rtol=1e-13,atol=1e-13)


def test_snow_fraction_parameter_derivative_and_zero():
    def fraction(snow):return canopy_wet_fractions(CanopyWater(.02,snow),1.5,.3,INTERCEPTION,canopy_fraction=.4).snow_cover
    f=jax.jit(fraction);eps=1e-6
    analytic=jax.jit(jax.grad(fraction))(.05)
    np.testing.assert_allclose(analytic,(f(.05+eps)-f(.05-eps))/(2*eps),rtol=1e-8)
    assert jnp.isfinite(jax.grad(fraction)(0.)) and fraction(0.)==0.


def test_patch_responses_share_an_atomic_site_clock():
    canopy = prepare().radiation_geometry
    bare = canopy._replace(nrad=jnp.zeros_like(canopy.nrad))
    candidate = jax.tree.map(lambda x, y: jnp.stack((x, y)), canopy, bare)
    cold = cold_radiation_clock(candidate)
    update = jax.jit(update_radiation_clock)
    installed = update(cold, candidate, True)
    assert installed.valid and installed.state.step == 1
    for slot, patch in enumerate((canopy, bare)):
        expected = norman_radiation(patch)
        actual = jax.tree.map(lambda x: x[slot], installed.state.response)
        jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=1e-13),
                     actual, expected)
    rejected = update(installed.state, candidate, True,
                      candidate_valid=jnp.array([True, False]))
    assert not rejected.valid
    jax.tree.map(np.testing.assert_array_equal, rejected.state, installed.state)


def test_cold_defaults_first_forced_update_and_next_record_flux():
    initial=prepare();clock=cold_radiation_clock(initial.radiation_geometry)
    current=prepare(clock)
    assert current.valid and clock.initial_defaults
    np.testing.assert_allclose(current.vegetated_shortwave.reflected,.2*(ENV.direct_shortwave+ENV.diffuse_shortwave))
    np.testing.assert_allclose(current.vegetated_shortwave.canopy_absorbed,0.)
    np.testing.assert_allclose(current.vegetated_shortwave.ground_absorbed,.8*(ENV.direct_shortwave+ENV.diffuse_shortwave))
    assert vegetation_physiology(current,TRAITS,ENV).canopy.patch.leaf_gpp==0.
    snow=canopy_wet_fractions(CanopyWater(0.,.1),1.5,.3,INTERCEPTION,canopy_fraction=.4)
    candidate=initial.radiation_geometry._replace(canopy_snow=snow.snow_cover,coszen=jnp.asarray(.7))
    updated=jax.jit(update_radiation_clock)(clock,candidate,False)
    assert updated.valid and updated.updated and updated.state.step==1 and updated.state.updates==1
    assert not updated.state.initial_defaults
    next_step=prepare(updated.state)
    direct_geometry=candidate._replace(ground_albedo_direct=clock.geometry.ground_albedo_direct,
        ground_albedo_diffuse=clock.geometry.ground_albedo_diffuse)
    from gpu_ctsm.radiation import apply_shortwave
    direct=apply_shortwave(direct_geometry,norman_radiation(direct_geometry),ENV.direct_shortwave,ENV.diffuse_shortwave)
    assert next_step.valid
    np.testing.assert_allclose(next_step.vegetated_shortwave.reflected,direct.reflected,rtol=1e-13)
    np.testing.assert_allclose(next_step.vegetated_shortwave.leaf_par,direct.leaf_par,rtol=1e-13)
    np.testing.assert_array_equal(updated.state.geometry.ground_albedo_direct,.2)
    full_albedo=update_radiation_clock(clock,candidate,True)
    np.testing.assert_array_equal(full_albedo.state.geometry.ground_albedo_direct,candidate.ground_albedo_direct)
    assert jnp.sum(next_step.vegetated_shortwave.reflected)>jnp.sum(initial.vegetated_shortwave.reflected)


def test_held_dark_optics_reflect_for_canopy_and_bare_patch():
    initial = prepare()
    geometry = initial.radiation_geometry
    clock = cold_radiation_clock(geometry)
    dark = update_radiation_clock(clock, geometry._replace(coszen=jnp.asarray(-.01)), True)
    assert dark.valid
    # The current atmospheric record has a positive zenith cosine.
    assert ENV.coszen > 0.
    prepared = prepare(dark.state)
    assert 0. < prepared.vegetated_fraction < 1.
    flux = prepared.patch_shortwave
    assert flux.valid
    np.testing.assert_allclose(flux.reflected, ENV.direct_shortwave + ENV.diffuse_shortwave)
    np.testing.assert_array_equal(flux.canopy_absorbed, 0.)
    np.testing.assert_array_equal(flux.ground_absorbed, 0.)
    np.testing.assert_allclose(flux.budget_error, 0., atol=1e-12)


def test_clock_hold_refresh_and_failed_record_are_atomic():
    p=prepare();initial=cold_radiation_clock(p.radiation_geometry)
    candidate=p.radiation_geometry._replace(canopy_snow=jnp.asarray(.6))
    failed=update_radiation_clock(initial,candidate,True,completed=False)
    assert not failed.valid and not failed.updated
    jax.tree.map(np.testing.assert_array_equal,failed.state,initial)
    first=update_radiation_clock(initial,candidate,False)
    bad=candidate._replace(canopy_snow=jnp.asarray(2.))
    rejected=update_radiation_clock(first.state,bad,True)
    assert not rejected.valid and not rejected.updated
    jax.tree.map(np.testing.assert_array_equal,rejected.state,first.state)
    held=update_radiation_clock(first.state,bad,False)
    assert held.valid and not held.updated and held.state.step==2 and held.state.updates==1
    jax.tree.map(np.testing.assert_array_equal,held.state.response,first.state.response)
    fresh=update_radiation_clock(held.state,candidate._replace(canopy_snow=jnp.asarray(.1)),True)
    assert fresh.valid and fresh.updated and fresh.state.step==3 and fresh.state.updates==2
    assert fresh.state.geometry.canopy_snow==.1
    with pytest.raises(ValueError,match='capacities'):
        update_radiation_clock(initial,candidate._replace(nrad=jnp.ones((2,2),int)),True)


def test_cached_coefficients_use_current_exposed_lai_and_gradients():
    p=prepare();clock=cold_radiation_clock(p.radiation_geometry)
    grown=example.INITIAL._replace(carbon=example.INITIAL.carbon._replace(leaf=example.INITIAL.carbon.leaf*1.1))
    def response(snow):
        candidate=p.radiation_geometry._replace(canopy_snow=snow)
        memory=update_radiation_clock(clock,candidate,True).state
        now=prepare(memory,state=grown)
        return jnp.sum(now.vegetated_shortwave.reflected)
    f=jax.jit(response);eps=1e-5
    ad=jax.jit(jax.grad(response))(.4);fd=(f(.4+eps)-f(.4-eps))/(2*eps)
    assert jnp.isfinite(ad) and abs(ad)>1e-4
    np.testing.assert_allclose(ad,fd,rtol=1e-6)
    updated=update_radiation_clock(clock,p.radiation_geometry._replace(canopy_snow=jnp.asarray(.4)),True).state
    now=prepare(updated,state=grown)
    assert now.valid
    # FatesSunShadeFracs multiplies the cached sun fraction by CURRENT exposed LAI.
    expected=(now.radiation_geometry.exposed_lai*now.radiation_geometry.canopy_area)[...,None]*jnp.stack(
        (updated.response.sunlit_fraction,1.-updated.response.sunlit_fraction),axis=-1)
    np.testing.assert_allclose(now.vegetated_shortwave.leaf_area,expected,rtol=1e-13)
    np.testing.assert_allclose(now.radiation.leaf_absorption,updated.response.leaf_absorption,rtol=0.,atol=0.)


def test_source_policy_preserves_buried_bin_result_and_quality_flag():
    index=next(i for i,c in enumerate(RADIATION_CASES) if c['name']=='buried_lower_bin')
    x=radiation_inputs(index)
    strict=norman_radiation(x)
    source=jax.jit(lambda y:norman_radiation(y,validity_policy='source'))(x)
    assert not strict.valid and not strict.physical_valid
    assert source.valid and not source.physical_valid
    for name,expected in RADIATION_CASES[index]['expected'].items():
        actual=source.raw_budget_error[1] if name=='diffuse_budget_error' else getattr(source,name)
        np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=1e-13)
    # The source ConvertPar branch skips negative absorbed light, not a modified solver output.
    from gpu_ctsm.radiation import apply_shortwave
    flux=apply_shortwave(x,source,jnp.array([250.,200.]),jnp.array([80.,100.]))
    assert flux.valid and jnp.all(flux.leaf_par>=0.)
    assert jnp.any(flux.absorbed_par<0.)
    cold=cold_radiation_clock(x)
    rejected=update_radiation_clock(cold,x,True)
    assert not rejected.valid and rejected.state.step==0
    accepted=update_radiation_clock(cold,x,True,validity_policy='source')
    assert accepted.valid and accepted.state.step==1 and not accepted.state.response.physical_valid
    assert not prepare(accepted.state).valid
    assert prepare(accepted.state,validity_policy='source').valid
    assert not update_radiation_clock(accepted.state,x,False).valid
    held=update_radiation_clock(accepted.state,x,False,validity_policy='source')
    assert held.valid and not held.updated and held.state.step==2
    with pytest.raises(ValueError,match='validity_policy'):
        norman_radiation(x,validity_policy='unknown')


def test_source_policy_retains_large_gap_budget_diagnostic():
    x=radiation_inputs(5)
    profile=jnp.array([[[.3,0.,0.],[0.,0.,0.]],[[.2,0.,0.],[0.,0.,0.]],
                       [[.1,0.,0.],[0.,0.,0.]]])
    area=jnp.array([[[1.,0.,0.],[0.,0.,0.]],[[.3,0.,0.],[0.,0.,0.]],
                    [[.1,0.,0.],[0.,0.,0.]]])
    x=x._replace(exposed_lai=profile,exposed_sai=profile*.2,canopy_area=area,
        nrad=jnp.array([[1,0],[1,0],[1,0]]))
    strict=norman_radiation(x)
    source=norman_radiation(x,validity_policy='source')
    assert jnp.max(jnp.abs(source.raw_budget_error))>.15
    assert source.valid and not source.physical_valid and not strict.valid
    np.testing.assert_allclose(source.albedo,strict.albedo,rtol=0.,atol=0.)
    np.testing.assert_allclose(source.albedo+source.canopy_absorption+source.ground_absorption,
        1.,rtol=0.,atol=1e-9)
