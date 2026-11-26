"""Atomic donor transfer with actual litter/count kernels and native insertion."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.patch_treefall_transfer import donate_treefall_patch
from gpu_ctsm.demography.fusion import FusionExtra
from gpu_ctsm.state.litter import TissueLitterParameters
from test_patch_pair import inputs as patches


def inputs(capacity=6):
    receiver,donor=patches(index=2,capacity=capacity)
    donor=donor._replace(area=jnp.array(100.),cohorts=donor.cohorts._replace(
        canopy_layer=donor.cohorts.canopy_layer.at[1:3].set(2)))
    receiver=receiver._replace(area=jnp.array(20.),age=jnp.array(0.),
        litter=jax.tree.map(jnp.zeros_like,receiver.litter))
    n=donor.cohorts.active.size
    tissue=TissueLitterParameters(jnp.arange(n)!=2,jnp.full(n,.7),
        jnp.tile(jnp.array([.4,.35,.25]),(n,1)),jnp.tile(jnp.array([.3,.4,.3]),(n,1)),
        jnp.tile(jnp.array([.1,.2,.3,.4]),(n,1)))
    return donor,receiver,jnp.tile(jnp.array([.4,.6]),(n,1)),tissue


def cohort_copy(donor,copies):return FusionExtra(copies.memory.extra,jnp.array(True))


def patch_copy(donor,receiver,proposal):
    # Explicit fixture rule: source CopyPatchMeansTimers overwrites receiver
    # history from this donor. Held fuel is not a running-mean state.
    return FusionExtra({**receiver.extra,'temperature':donor.extra['temperature']},jnp.array(True))


def run(donor,receiver,roots,tissue,*,cohort=cohort_copy,patch=patch_copy):
    return donate_treefall_patch(donor,receiver,20.,jnp.full(donor.cohorts.active.shape,.1),roots,tissue,
        jnp.full(donor.cohorts.active.shape,.4),pft_capacity=3,disturbance_fraction=.8,
        understory_death=.3,cohort_copy=cohort,patch_copy=patch,
        donor_update=lambda d,p:FusionExtra(d.extra,jnp.array(True)))


def test_atomic_transfer_preserves_all_perplant_memories_and_discards_zero_top_copy():
    donor,receiver,roots,tissue=inputs()
    out=jax.jit(run)(donor,receiver,roots,tissue)
    assert out.valid and not out.overflow
    assert out.donor.area==80. and out.receiver.area==20.
    assert abs(out.carbon_residual)<1e-10 and abs(out.number_residual)<1e-12
    assert jnp.sum(out.receiver.cohorts.active)==2
    assert jnp.sum(out.receiver.cohorts.active&(out.receiver.cohorts.number==0.))==0
    active=np.flatnonzero(np.asarray(out.receiver.cohorts.active))
    for i in active:
        assert out.source_patch[i]==1
        source=int(out.source_cohort[i]);s=out.receiver.cohorts
        assert s.canopy_layer[i]==1 and out.receiver.canopy.yesterday_layer[i]==1.
        assert out.receiver.canopy.crown_area[i]==donor.canopy.crown_area[source]
        jax.tree.map(lambda a,b:np.testing.assert_array_equal(a[i],b[source]),s.plants,donor.cohorts.plants)
        jax.tree.map(lambda a,b:np.testing.assert_array_equal(a[i],b[source]),s.memory,donor.cohorts.memory)
    jax.tree.map(np.testing.assert_array_equal,out.receiver.extra['temperature'],donor.extra['temperature'])
    jax.tree.map(np.testing.assert_array_equal,out.donor.extra,donor.extra)
    np.testing.assert_allclose(out.donor.cohorts.number[:3],
        [donor.cohorts.number[0]*(1.-.8*.1/365.),donor.cohorts.number[1]*.8,donor.cohorts.number[2]*.8],rtol=1e-15)


def test_native_copy_order_across_multiple_donors_and_last_history_wins():
    donor,receiver,roots,tissue=inputs(capacity=9)
    receiver=receiver._replace(area=jnp.array(40.))
    first=run(donor,receiver,roots,tissue);assert first.valid
    younger=donor._replace(identifier=jnp.array(12,jnp.int32),
        extra={**donor.extra,'temperature':donor.extra['temperature']._replace(mean=jnp.array(277.))})
    second=run(younger,first.receiver,roots,tissue)
    assert second.valid and jnp.sum(second.receiver.cohorts.active)==4
    assert second.receiver.extra['temperature'].mean==277.
    # Second donor equal-height insertions precede existing equal-height rows.
    np.testing.assert_array_equal(second.source_patch[:4],[1,1,0,0])


def test_overflow_and_late_history_failure_restore_all_stocks_cohorts_and_memories():
    donor,receiver,roots,tissue=inputs(capacity=3)
    receiver=receiver._replace(cohorts=donor.cohorts)
    out=run(donor,receiver,roots,tissue)
    assert out.overflow and not out.valid
    jax.tree.map(np.testing.assert_array_equal,out.donor,donor)
    jax.tree.map(np.testing.assert_array_equal,out.receiver,receiver)
    donor,receiver,roots,tissue=inputs()
    fail=lambda d,r,p:FusionExtra(r.extra,jnp.array(False))
    out=run(donor,receiver,roots,tissue,patch=fail)
    assert not out.valid and not out.overflow
    jax.tree.map(np.testing.assert_array_equal,out.donor,donor)
    jax.tree.map(np.testing.assert_array_equal,out.receiver,receiver)
    assert all(jnp.all(x==0.) for x in out.litter_diagnostics)
    for cohort,patch,message in ((None,patch_copy,'cohort host memories'),(cohort_copy,None,'patch host memories')):
        with pytest.raises(ValueError,match=message):run(donor,receiver,roots,tissue,cohort=cohort,patch=patch)


def test_whole_transfer_reverse_derivative_matches_survivor_count():
    donor,receiver,roots,tissue=inputs()
    def value(storage):
        s=donor.cohorts
        d=donor._replace(cohorts=s._replace(plants=s.plants._replace(carbon=s.plants.carbon._replace(storage=storage))))
        out=run(d,receiver,roots,tissue)
        return jnp.sum(jnp.where(out.receiver.cohorts.active,
            out.receiver.cohorts.number*out.receiver.cohorts.plants.carbon.storage,0.))
    gradient=jax.jit(jax.grad(value))(donor.cohorts.plants.carbon.storage)
    expected=jnp.zeros_like(gradient).at[1].set(donor.cohorts.number[1]*.2*.7).at[2].set(donor.cohorts.number[2]*.2)
    np.testing.assert_allclose(gradient,expected,rtol=2e-15)


def test_secondary_anthropogenic_age_accumulates_area_weighted_and_primary_stays_unset():
    donor,receiver,roots,tissue=inputs()
    secondary=jnp.array(2,jnp.int32)
    d=donor._replace(landuse=secondary,anthropogenic_age=jnp.array(30.))
    r=receiver._replace(landuse=secondary,area=jnp.array(50.),anthropogenic_age=jnp.array(4.))
    out=run(d,r,roots,tissue)
    assert out.valid
    np.testing.assert_allclose(out.receiver.anthropogenic_age,16.,rtol=1e-15)
    primary=run(donor,receiver,roots,tissue)
    assert primary.valid and primary.receiver.anthropogenic_age==receiver.anthropogenic_age
