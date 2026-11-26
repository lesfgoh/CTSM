import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.fates_patch_boundary import fates_patch_roots,FatesPatchRoots

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/fates_patch_roots_reference.json').read_text())


def export(case=0,number=10.,crown=5.):
    roots=jnp.array([[.1,.2,.3,.4],[.4,.3,.2,.1],[.25,.25,.25,.25]])
    isnew=jnp.array([False,case==1,False]) if case!=3 else jnp.ones(3,bool)
    return fates_patch_roots(roots,jnp.array([.2,.5,.1]),jnp.array([number,2.,0.]),
        jnp.array([crown,15.,0.]),jnp.array([True,False,True]),jnp.array([0,0,1]),
        jnp.array([100.,50.]),isnew,bare=jnp.array([case==2,False]))


@pytest.mark.parametrize('case',range(4))
def test_patch_roots_and_woody_exports_match_compiled_native_expressions(case):
    out=jax.jit(lambda:export(case))()
    assert out.valid
    expected=np.asarray(REFERENCE['cases'][case])
    np.testing.assert_allclose(out.root_fraction,expected[:8].reshape(2,4),rtol=1e-14)
    np.testing.assert_allclose(out.fine_root_carbon,expected[8:10],rtol=1e-14)
    np.testing.assert_allclose(out.woody_fraction,expected[10:],rtol=1e-14)
    if case==0:
        # Source includes a non-new zero-population cohort's root profile.
        np.testing.assert_allclose(out.root_fraction[1],.25)


def test_distinct_source_weights_and_conditional_gradients():
    base=export();many=export(number=100.)
    np.testing.assert_array_equal(base.root_fraction,many.root_fraction)
    np.testing.assert_array_equal(base.woody_fraction,many.woody_fraction)
    assert many.fine_root_carbon[0]>base.fine_root_carbon[0]
    value=lambda x:export(number=x[0],crown=x[1]).fine_root_carbon[0]+export(number=x[0],crown=x[1]).woody_fraction[0]
    point=jnp.array([10.,5.]);derivative=jax.jit(jax.grad(value))(point);epsilon=1e-4
    expected=jnp.array([(value(point.at[i].add(epsilon))-value(point.at[i].add(-epsilon)))/(2.*epsilon) for i in range(2)])
    np.testing.assert_allclose(derivative,expected,rtol=1e-9)


def test_inactive_payloads_are_sanitized_and_bad_active_profiles_rejected():
    def run(active):
        return fates_patch_roots(jnp.array([[.4,.6],[jnp.nan,jnp.nan]]),jnp.array([1.,jnp.nan]),
            jnp.array([2.,jnp.nan]),jnp.array([1.,jnp.nan]),jnp.ones(2,bool),
            jnp.array([0,99]),jnp.ones(1),jnp.zeros(2,bool),active=active)
    good=jax.jit(run)(jnp.array([True,False]))
    assert good.valid and jnp.all(jnp.isfinite(good.root_fraction))
    assert not run(jnp.ones(2,bool)).valid


def test_held_patch_boundary_overrides_templates_and_gates_atomic_soil_gas_acceptance():
    from test_biogeochemical_record import setup
    from gpu_ctsm.driver.biogeochemical_record import accept_biogeochemical_record
    initial,record,inputs=setup()
    roots=FatesPatchRoots(inputs.gas_forcing.patches.root_fraction,jnp.ones(2),jnp.array([1.,.5]),jnp.array(True))
    inputs=inputs._replace(patch_root_boundary=roots,nongrass_porosity_ratio=.1)
    run=jax.jit(lambda inputs:accept_biogeochemical_record(initial,record,inputs,supplemental_nitrogen=True))
    out=run(inputs)
    assert out.committed
    patches=inputs.gas_forcing.patches
    changed=inputs._replace(gas_forcing=inputs.gas_forcing._replace(patches=patches._replace(
        root_fraction=jnp.zeros_like(patches.root_fraction),tiller_porosity=jnp.zeros_like(patches.tiller_porosity))))
    again=run(changed)
    assert again.committed
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint,again.checkpoint)
    failed=run(inputs._replace(patch_root_boundary=roots._replace(valid=jnp.array(False))))
    assert not failed.committed
    jax.tree.map(np.testing.assert_array_equal,failed.checkpoint.biogeochemistry,initial.biogeochemistry)


def test_demographic_export_tracks_cohort_counts_and_uses_patch_slots():
    from gpu_ctsm.biogeochem.fates_patch_boundary import demographic_patch_roots
    from test_patch_pair import inputs

    young, old = inputs()
    old = old._replace(active=jnp.array(False), area=jnp.array(jnp.nan))
    patches = jax.tree.map(lambda a, b: jnp.stack((a, b)), young, old)
    profiles = jnp.array([[1., 0.], [.5, .5], [0., 1.]])
    woody = jnp.array([True, False, True])
    export = jax.jit(demographic_patch_roots)
    out = export(patches, profiles, woody)
    assert out.valid
    np.testing.assert_allclose(out.root_fraction, [[.5, .5], [0., 0.]])
    expected = jnp.sum(young.cohorts.number * young.cohorts.plants.carbon.fine_root)
    np.testing.assert_allclose(out.fine_root_carbon, [1000. * expected / young.area, 0.])
    changed = patches._replace(cohorts=patches.cohorts._replace(
        number=patches.cohorts.number.at[0].multiply(2.)))
    second = export(changed, profiles, woody)
    np.testing.assert_allclose(second.fine_root_carbon, out.fine_root_carbon * 2.)
    np.testing.assert_array_equal(second.root_fraction, out.root_fraction)
