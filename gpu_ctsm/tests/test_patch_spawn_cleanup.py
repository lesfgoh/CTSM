"""Real post-spawning termination/fusion with cached canopy memory and rollback."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.demography.patch_spawn_cleanup import cleanup_spawn_patch
from gpu_ctsm.demography.fusion import FusionExtra
from gpu_ctsm.state.litter import TissueLitterParameters
from test_treefall_transfer import inputs,run as transfer
from test_fusion import analytic_geometry


def mapping(s):
    n=s.active.size
    return jnp.tile(jnp.array([.4,.6]),(n,1)),TissueLitterParameters(jnp.ones(n,bool),jnp.full(n,.7),
        jnp.tile(jnp.array([.4,.35,.25]),(n,1)),jnp.tile(jnp.array([.3,.4,.3]),(n,1)),
        jnp.tile(jnp.array([.1,.2,.3,.4]),(n,1)))


def memory(a,b,p,g):
    return FusionExtra({'identity':a.memory.extra['identity'],
        'marker':(a.number*a.memory.extra['marker']+b.number*b.memory.extra['marker'])/p.number},jnp.array(True))


def input_patch():
    donor,receiver,roots,tissue=inputs()
    s=donor.cohorts
    s=s._replace(pft=jnp.where(s.active,0,-1).astype(jnp.int32),
        memory=s.memory._replace(carbon=s.memory.carbon._replace(elapsed=s.active*1000.)))
    donor=donor._replace(cohorts=s)
    out=transfer(donor,receiver,roots,tissue._replace(woody=jnp.ones_like(tissue.woody)))
    assert out.valid
    return out.receiver


def run(patch,mapping=mapping,extra=memory):
    return cleanup_spawn_patch(patch,analytic_geometry,mapping,pft_capacity=3,nclmax=2,
        size_tolerance=.01,age_tolerance=.4,max_cohorts=6,max_fusion_passes=1,extra_fusion=extra)


def test_real_spawn_transfer_then_cohort_fusion_preserves_patch_stock_and_yesterday():
    patch=input_patch()
    out=jax.jit(run)(patch)
    assert out.valid and out.fusion.fusions==1
    assert jnp.sum(out.patch.cohorts.active)==1
    assert jnp.sum(out.level_one.decision.terminate)==0
    assert jnp.sum(out.level_two.decision.terminate)==0
    np.testing.assert_allclose(out.patch.canopy.yesterday_layer[out.patch.cohorts.active],1.,rtol=1e-15)
    assert abs(out.carbon_residual)<1e-10
    jax.tree.map(np.testing.assert_array_equal,out.patch.extra,patch.extra)


def test_real_sparse_and_depleted_deletions_compact_canopy_and_preserve_seed_receipts():
    patch=input_patch();s=patch.cohorts
    # Both are old non-new cohorts. First disappears at level one, second at two.
    s=s._replace(number=s.number.at[0].set(0.),plants=s.plants._replace(
        carbon=s.plants.carbon._replace(storage=s.plants.carbon.storage.at[1].set(-.01))))
    patch=patch._replace(cohorts=s)
    out=jax.jit(run)(patch)
    assert out.valid and not jnp.any(out.patch.cohorts.active)
    assert jnp.sum(out.level_one.decision.terminate)==1
    assert jnp.sum(out.level_two.decision.terminate)==1
    assert jnp.all(out.patch.canopy.crown_area==0.) and jnp.all(out.patch.canopy.yesterday_layer==0.)
    for field in ('seeds','incoming','fragmented','seed_local','seed_external','seed_decay','germination'):
        jax.tree.map(np.testing.assert_array_equal,getattr(out.patch.litter,field),getattr(patch.litter,field))
    assert abs(out.carbon_residual)<1e-10


def test_late_mapping_failure_restores_deleted_cohorts_litter_and_canopy():
    patch=input_patch();s=patch.cohorts
    patch=patch._replace(cohorts=s._replace(number=s.number.at[0].set(0.),plants=s.plants._replace(
        carbon=s.plants.carbon._replace(storage=s.plants.carbon.storage.at[1].set(-.01)))))
    def bad(s):
        roots,tissue=mapping(s)
        return roots*jnp.where(jnp.any(s.active&(s.number==0.)),1.,.5),tissue
    out=run(patch,mapping=bad)
    assert out.level_one.valid and not out.level_two.valid and not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.patch,patch)


def test_whole_cleanup_reverse_derivative_matches_absolute_initial_number():
    from gpu_ctsm.biogeochem.turnover import active_pools,carbon_total
    patch=input_patch();s=patch.cohorts
    def value(storage):
        p=patch._replace(cohorts=s._replace(plants=s.plants._replace(carbon=s.plants.carbon._replace(storage=storage))))
        out=run(p).patch.cohorts
        return jnp.sum(carbon_total(active_pools(out.plants.carbon,out.active))*jnp.where(out.active,out.number,0.))
    derivative=jax.jit(jax.grad(value))(s.plants.carbon.storage)
    np.testing.assert_allclose(derivative,jnp.where(s.active,s.number,0.),rtol=1e-13,atol=1e-14)
