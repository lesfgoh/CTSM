from pathlib import Path
import sys
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_vegetation_canopy import example,evaluate,TRAITS,ENV
from gpu_ctsm.driver.vegetation_canopy import prepare_vegetation_radiation,vegetation_physiology
from gpu_ctsm.driver.vegetated_land import prepare_vegetated_land,vegetation_boundary_properties

# The example assembles reusable package kernels with synthetic soil/forcing.
sys.path.insert(0,str(Path(__file__).parents[1]/'examples'))
import vegetated_land as coupled


def test_cached_physiology_matches_composed_path_and_source_structural_weights():
    prep=prepare_vegetation_radiation(example.INITIAL,example.DENSITY,example.ALL,example.CROWN,
        example.AREA,.5,example.WIDTHS,example.OPTICS,TRAITS,ENV,height_mode=3,leaf_mode=2)
    out=vegetation_physiology(prep,TRAITS,ENV,tolerance_pa=1e-6)
    old=evaluate()
    assert out.valid
    np.testing.assert_allclose(out.canopy.cohorts.gpp,old.canopy.cohorts.gpp,rtol=1e-13)
    b=vegetation_boundary_properties(prep,coupled.EXCHANGE)
    assert b.valid
    weights=prep.crown_fraction/prep.vegetated_fraction
    np.testing.assert_allclose(b.roughness,jnp.sum(.1*prep.geometry.height*weights),rtol=1e-13)
    np.testing.assert_allclose(b.displacement,jnp.sum(.67*prep.geometry.height*weights),rtol=1e-13)
    np.testing.assert_allclose(b.canopy_emissivity,1.-jnp.exp(-(b.exposed_lai+b.exposed_sai)),atol=1e-14)
    assert b.height==jnp.max(prep.geometry.height)


def test_current_vegetation_land_problem_area_and_emissivity():
    record=jax.tree.map(lambda x:x[24],coupled.records())
    problem=prepare_vegetated_land(example.INITIAL,example.DENSITY,example.ALL,example.CROWN,
        example.AREA,.5,example.WIDTHS,example.OPTICS,TRAITS,record,coupled.LAND.land.soil.temperature[0],
        record.specific_humidity,coupled.LAND.land.canopy,900.,coupled.EXCHANGE,height_mode=3,leaf_mode=2)
    assert problem.valid and 0.<problem.mosaic.fraction<1.
    np.testing.assert_allclose(problem.energy_inputs.absorbed_shortwave*problem.mosaic.fraction,
        jnp.sum(problem.radiation.patch_shortwave.canopy_absorbed),rtol=1e-13)
    mixed=problem.mosaic.fraction*problem.ground_shortwave+(1.-problem.mosaic.fraction)*problem.mosaic.bare_absorbed_shortwave
    np.testing.assert_allclose(mixed,jnp.full(3,jnp.sum(problem.radiation.patch_shortwave.ground_absorbed)),rtol=1e-13)


def test_fates_interval_couples_leaf_heat_water_and_carbon():
    record=jax.tree.map(lambda x:x[24],coupled.records())
    out=jax.jit(coupled.integrate)(coupled.LAND,example.INITIAL,record,50.)
    assert out.valid and out.accepted_steps>=2
    assert jnp.all(out.integrated_rates.gross>0.)
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-4


def test_pft_root_parameter_gradient_through_real_land_interval():
    from gpu_ctsm.biogeophys.root_profiles import source_root_profile
    record=jax.tree.map(lambda x:x[24],coupled.records())
    def response(beta):
        profiles=coupled.PFT_ROOTS.at[1].set(source_root_profile(coupled.GRID.interfaces,beta,mode=1).fractions)
        out=coupled.integrate(coupled.LAND,example.INITIAL,record,50.,profiles)
        return out.state.land.soil.liquid[0]
    f=jax.jit(response);eps=1e-5
    analytic=jax.jit(jax.grad(response))(.976)
    numerical=(f(.976+eps)-f(.976-eps))/(2*eps)
    assert jnp.isfinite(analytic) and jnp.abs(analytic)>1e-8
    np.testing.assert_allclose(analytic,numerical,rtol=5e-4,atol=1e-7)


def test_shared_pft_mapping_in_coupled_accepted_interval():
    record=jax.tree.map(lambda x:x[24],coupled.records())
    out=jax.jit(lambda:coupled.integrate(coupled.LAND,example.INITIAL,record,
        cohort_pft=jnp.array([0,0])))()
    assert out.valid and out.accepted_steps>=2
    assert jnp.all(out.integrated_rates.gross>0.)
    assert jnp.all(out.state.auxiliary>0.)
    assert abs(out.water_residual)<1e-9
    assert abs(out.energy_residual)<1e-3


def test_shared_pft_coupled_interval_gradient():
    record=jax.tree.map(lambda x:x[24],coupled.records())
    def response(vcmax):
        out=coupled.integrate(coupled.LAND,example.INITIAL,record,vcmax,
            cohort_pft=jnp.array([0,0]))
        return jnp.sum(out.integrated_rates.gross*example.DENSITY)
    f=jax.jit(response);eps=.01
    analytic=jax.jit(jax.grad(response))(50.)
    numerical=(f(50.+eps)-f(50.-eps))/(2*eps)
    assert jnp.isfinite(analytic) and abs(analytic)>1e-12
    np.testing.assert_allclose(analytic,numerical,rtol=2e-3,atol=1e-12)


def test_two_strata_coupled_accepted_interval():
    record=jax.tree.map(lambda x:x[24],coupled.records())
    out=jax.jit(lambda:coupled.integrate(coupled.LAND,example.INITIAL,record,
        cohort_stratum=jnp.array([1,0]),strata=2))()
    assert out.valid and out.accepted_steps>=2
    assert jnp.all(out.integrated_rates.gross>0.) and jnp.all(out.state.auxiliary>0.)
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-4


def test_two_strata_coupled_upper_leaf_carbon_gradient():
    record=jax.tree.map(lambda x:x[24],coupled.records())
    def response(factor):
        plants=example.INITIAL._replace(carbon=example.INITIAL.carbon._replace(
            leaf=example.INITIAL.carbon.leaf.at[1].multiply(factor)))
        out=coupled.integrate(coupled.LAND,plants,record,cohort_stratum=jnp.array([1,0]),strata=2)
        return out.integrated_rates.gross[0]
    f=jax.jit(response);eps=1e-4
    analytic=jax.jit(jax.grad(response))(1.)
    numerical=(f(1.+eps)-f(1.-eps))/(2*eps)
    assert jnp.isfinite(analytic) and abs(analytic)>1e-12
    np.testing.assert_allclose(analytic,numerical,rtol=2e-3,atol=1e-12)


def test_physical_interval_consumes_demographic_population():
    from test_patch_pair import inputs

    patch, _ = inputs()
    cohorts = jax.tree.map(lambda x: x[:2], patch.cohorts)
    plants = example.INITIAL._replace(phenology=cohorts.plants.phenology)
    cohorts = cohorts._replace(plants=plants, number=coupled.DENSITY * 2.,
        pft=coupled.PFT_IDS, canopy_layer=jnp.ones(2, jnp.int32),
        canopy_trim=jnp.broadcast_to(coupled.ALL.canopy_trim, (2,)))
    patch = patch._replace(cohorts=cohorts, area=jnp.array(2.), layers=jnp.array(1, jnp.int32))
    record = jax.tree.map(lambda x: x[24], coupled.records())
    run = jax.jit(lambda p: coupled.integrate(coupled.LAND, plants, record,
                                             patch=p, record_seconds=900.))
    full = run(patch)
    sparse = run(patch._replace(cohorts=cohorts._replace(number=cohorts.number * .5)))
    assert full.valid and sparse.valid
    assert jnp.all(full.integrated_rates.gross > 0.)
    assert abs(full.water_residual) < 1e-8 and abs(sparse.water_residual) < 1e-8
    assert not jnp.array_equal(full.state.land.canopy.liquid, sparse.state.land.canopy.liquid) or (
        not jnp.array_equal(full.integrated_rates.gross, sparse.integrated_rates.gross))
