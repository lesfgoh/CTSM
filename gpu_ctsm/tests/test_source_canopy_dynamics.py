import jax
import jax.numpy as jnp
import numpy as np

from gpu_ctsm.demography.fusion import FusionExtra
from gpu_ctsm.driver.source_canopy_dynamics import organize_patch_canopy, source_canopy_dynamics
from test_canopy import area, geometry, extra_area, extra_transfer
from test_patch_spawn_cleanup import mapping, memory
from test_treefall_spawning import inputs


def test_site_canopy_updates_actual_patch_canopies_and_rolls_back_after_late_failure():
    site = inputs()

    def organize(patch, spread, bad_id):
        result = organize_patch_canopy(patch, area, geometry, mapping,
            competition_exponent=2., size_tolerance=.01, age_tolerance=.4,
            max_cohorts=6, nclmax=2, pft_capacity=3, max_fusion_passes=1,
            extra_area_update=extra_area, extra_transfer=extra_transfer,
            extra_fusion=memory)
        return FusionExtra(result.memory, result.valid & (patch.identifier != bad_id))

    def run(bad_id):
        return source_canopy_dynamics(site, .5, 200., .9,
            lambda p, s: area(p.cohorts), lambda p: p.cohorts.active,
            lambda p, s: organize(p, s, bad_id))

    compiled = jax.jit(run)
    out = compiled(-1)
    assert out.valid and out.spread == .55
    assert out.top_woody_area > 0.
    assert jnp.any(out.patches.canopy.crown_area != site.canopy.crown_area)
    failed = compiled(12)
    assert not failed.valid and failed.spread == .5
    jax.tree.map(np.testing.assert_array_equal, failed.patches, site)
