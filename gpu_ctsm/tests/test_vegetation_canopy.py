import importlib.util
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

spec=importlib.util.spec_from_file_location('vegetation_feedback',Path(__file__).parents[1]/'examples/vegetation_feedback.py')
example=importlib.util.module_from_spec(spec);spec.loader.exec_module(example)
from gpu_ctsm.driver.vegetation_canopy import CanopyTraits,LeafEnvironment,vegetation_canopy

TRAITS=CanopyTraits(50.,83.5,1e6,1.5,.00963,2.43,2.525e-6,example.RATES)
ENV=LeafEnvironment(300.,.014,101325.,40.,21000.,100.,.8,.7,jnp.array([250.,200.]),jnp.array([80.,100.]))


def evaluate(state=example.INITIAL,env=ENV,traits=TRAITS,density=example.DENSITY,active=True):
    return vegetation_canopy(state,density,example.ALL,example.CROWN,example.AREA,.5,example.WIDTHS,
        example.OPTICS,traits,env,height_mode=3,leaf_mode=2,active=active,tolerance_pa=1e-6)


def test_actual_and_radiative_area_conventions_and_state_feedback():
    out=jax.jit(evaluate)()
    assert out.valid and 0.<out.vegetated_fraction<1.
    np.testing.assert_allclose(out.patch_shortwave.budget_error,
        out.vegetated_fraction*out.vegetated_shortwave.budget_error,atol=1e-12,rtol=0.)
    assert jnp.all(jnp.abs(out.patch_shortwave.budget_error)<(ENV.direct_shortwave+ENV.diffuse_shortwave)*1e-9+1e-12)
    np.testing.assert_allclose(out.crown_fraction,out.geometry.crown_area*example.DENSITY,rtol=1e-13)
    np.testing.assert_allclose(out.radiation_geometry.canopy_area[0,:,0].sum(),1.,atol=1e-14)
    np.testing.assert_allclose(jnp.sum(out.canopy.cohorts.gpp*example.DENSITY),out.canopy.patch.leaf_gpp,rtol=1e-13)
    # Check the actual source flux scaling, independently of normalized radiation weights.
    expected=jnp.sum(out.canopy.layers.gross*out.layers.exposed_lai,axis=-1)*out.geometry.crown_area*12e-9
    np.testing.assert_allclose(out.canopy.cohorts.gpp,expected,rtol=1e-13)
    changed=example.INITIAL._replace(carbon=example.INITIAL.carbon._replace(leaf=example.INITIAL.carbon.leaf*1.1))
    updated=jax.jit(evaluate)(changed)
    assert updated.valid
    assert jnp.all(updated.geometry.lai>out.geometry.lai)
    assert abs(updated.canopy.patch.leaf_gpp-out.canopy.patch.leaf_gpp)>1e-12


def test_physiology_geometry_gradient_and_night():
    def response(factor):
        s=example.INITIAL._replace(carbon=example.INITIAL.carbon._replace(leaf=example.INITIAL.carbon.leaf*factor))
        return evaluate(s).canopy.patch.leaf_gpp
    f=jax.jit(response);eps=1e-4
    np.testing.assert_allclose(jax.jit(jax.grad(response))(1.),(f(1.+eps)-f(1.-eps))/(2*eps),rtol=5e-3,atol=1e-12)
    night=jax.jit(lambda: evaluate(env=ENV._replace(coszen=-.2,direct_shortwave=jnp.zeros(2),diffuse_shortwave=jnp.zeros(2))))()
    assert night.valid and night.canopy.patch.leaf_gpp==0.
    assert jnp.all(night.canopy.cohorts.dark_respiration>0.)


def test_masks_vmap_and_overfull_footprints():
    state=jax.tree.map(lambda x:x.at[1].set(jnp.nan),example.INITIAL)
    out=jax.jit(lambda s:evaluate(s,active=jnp.array([True,False]),density=jnp.array([.02,jnp.nan])))(state)
    assert out.valid and out.canopy.cohorts.gpp[1]==0.
    assert not jax.jit(lambda:evaluate(density=example.DENSITY*10.))().valid
    batch=jax.tree.map(lambda x:jnp.stack((x,x)),example.INITIAL)
    mapped=jax.jit(jax.vmap(evaluate))(batch)
    assert jnp.all(mapped.valid)
    np.testing.assert_allclose(mapped.canopy.patch.leaf_gpp[0],mapped.canopy.patch.leaf_gpp[1])


def test_two_day_carbon_geometry_feedback_and_trajectory_ledger():
    from gpu_ctsm.biogeochem.turnover import carbon_total
    state,out=jax.jit(lambda:example.trajectory(50.,days=2))()
    _,frozen=jax.jit(lambda:example.trajectory(50.,days=2,freeze_geometry=True))()
    assert jnp.all(out.valid) and jnp.all(frozen.valid)
    assert jnp.all(state.diameter>example.INITIAL.diameter)
    difference=jnp.sum(example.DENSITY*(out.gross[-1]-frozen.gross[-1]))
    assert abs(difference)>1e-12
    np.testing.assert_allclose(out.gross[0],frozen.gross[0],rtol=1e-13)
    residual=carbon_total(state.carbon)-carbon_total(example.INITIAL.carbon)+jnp.sum(
        out.maintenance+out.growth_respiration+out.litter+out.pending-out.gross,axis=0)
    np.testing.assert_allclose(residual,0.,atol=1e-11)


def test_shortwave_mosaic_limits_and_cover_gradient():
    from gpu_ctsm.radiation import mix_patch_shortwave
    out=jax.jit(evaluate)()
    def mix(f):return mix_patch_shortwave(out.vegetated_shortwave,f,ENV.direct_shortwave,
        ENV.diffuse_shortwave,example.OPTICS.ground_albedo_direct,example.OPTICS.ground_albedo_diffuse)
    bare=mix(0.);full=mix(1.)
    np.testing.assert_allclose(bare.reflected,ENV.direct_shortwave*example.OPTICS.ground_albedo_direct+
        ENV.diffuse_shortwave*example.OPTICS.ground_albedo_diffuse,rtol=1e-13)
    np.testing.assert_array_equal(bare.canopy_absorbed,0.)
    np.testing.assert_allclose(full.canopy_absorbed,out.vegetated_shortwave.canopy_absorbed,rtol=1e-13)
    assert not mix(-.1).valid and not mix(1.1).valid
    response=lambda f:jnp.sum(mix(f).ground_absorbed)
    np.testing.assert_allclose(jax.grad(response)(.4),(response(.40001)-response(.39999))/.00002,rtol=1e-9)
    np.testing.assert_allclose(mix(.4).budget_error,.4*out.vegetated_shortwave.budget_error,atol=1e-12,rtol=0.)


def test_patch_radiation_uses_absolute_counts_and_accepted_canopy_layers():
    from gpu_ctsm.driver.vegetation_canopy import prepare_patch_vegetation_radiation
    from test_patch_pair import inputs

    patch, _ = inputs()
    cohorts = jax.tree.map(lambda x: x[:2], patch.cohorts)
    cohorts = cohorts._replace(plants=example.INITIAL._replace(phenology=cohorts.plants.phenology),
        number=example.DENSITY * 2., pft=jnp.arange(2, dtype=jnp.int32),
        canopy_layer=jnp.ones(2, jnp.int32), canopy_trim=jnp.broadcast_to(example.ALL.canopy_trim, (2,)))
    patch = patch._replace(cohorts=cohorts, area=jnp.array(2.), layers=jnp.array(1, jnp.int32))

    def prepare(p, **options):
        return prepare_patch_vegetation_radiation(p, example.ALL, example.CROWN,
            example.AREA, .5, example.WIDTHS, example.OPTICS, TRAITS, ENV,
            strata=2, height_mode=3, leaf_mode=2, **options)

    run = jax.jit(prepare)
    first = run(patch)
    assert first.valid
    np.testing.assert_allclose(first.plant_density, example.DENSITY)
    moved = patch._replace(layers=jnp.array(2, jnp.int32),
        cohorts=cohorts._replace(canopy_layer=jnp.array([2, 1], jnp.int32)))
    second = run(moved)
    assert second.valid and second.vegetated_fraction < first.vegetated_fraction
    assert not run(moved._replace(layers=patch.layers)).valid
    next_geometry = jax.jit(lambda p: prepare(p, geometry_only=True))(moved)
    assert next_geometry.valid
    np.testing.assert_array_equal(next_geometry.geometry.nrad, second.radiation_geometry.nrad)
    np.testing.assert_allclose(next_geometry.geometry.exposed_lai,
                               second.radiation_geometry.exposed_lai)
