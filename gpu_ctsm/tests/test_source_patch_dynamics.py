"""Composition of actual treefall and native patch consumers."""
import jax
import jax.numpy as jnp
import numpy as np

from gpu_ctsm.driver.source_patch_dynamics import source_treefall_patch_dynamics
from gpu_ctsm.demography.patch_fusion import fuse_patch_cohorts
from test_patch_pair import extra
from test_treefall_spawning import inputs, create_factory, transfer, cleanup, memory, analytic_geometry


def test_source_patch_sequence_commits_and_rejects_unhandled_disturbance():
    site = inputs()
    template = jax.tree.map(lambda x: x[0], site)

    def cohort_fusion(patch):
        return fuse_patch_cohorts(patch, analytic_geometry, pft_capacity=3,
            size_tolerance=.01, age_tolerance=.4, max_cohorts=6,
            max_passes=1, extra_fusion=memory)

    def advance(rates, driver):
        return source_treefall_patch_dynamics(site, rates, jnp.zeros((3, 1)),
            create_factory(template), transfer, cleanup, cohort_fusion,
            pft_capacity=3, site_area=200., next_identifier=jnp.array(20, jnp.int32),
            driver_landuse=driver, landuse_allowed=jnp.ones(1, bool),
            min_landuse_fraction=.001, maxpatches_by_landuse=(3,),
            profile_tolerance=0., patch_extra=extra, max_fusion_passes=2)

    run = jax.jit(advance)
    rates = jnp.zeros((3, 4)).at[:2, 0].set(.2)
    out = run(rates, jnp.ones(1))
    assert out.valid and out.spawning.groups_created == 1
    assert out.next_identifier == 21
    np.testing.assert_allclose(jnp.sum(out.patches.area), 200.)
    failed = run(rates.at[0, 1].set(.1), jnp.ones(1))
    assert not failed.valid and failed.next_identifier == 20
    jax.tree.map(np.testing.assert_array_equal, failed.patches, site)

    late = run(rates, jnp.array([-1.]))
    assert late.spawning.valid and late.spawning.groups_created == 1
    assert not late.termination.valid and not late.valid
    assert late.next_identifier == 20 and late.resize_error == 0.
    jax.tree.map(np.testing.assert_array_equal, late.patches, site)
