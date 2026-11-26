"""Source patch history defaults, distinct fixed/EMA fusion and real patch consumers."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.running_summary import FixedWindowDefinition,update_fixed_window
from gpu_ctsm.biogeochem.exponential_summary import update_exponential
from gpu_ctsm.demography.patch_history import (PatchHistoryDefinitions,TRSHistoryDefinitions,
    initialize_patch_histories,copy_patch_histories,fuse_patch_histories)
from gpu_ctsm.demography.patch_fusion import fuse_patch_pair
from gpu_ctsm.demography.fusion import FusionExtra
from test_patch_pair import inputs


def definitions(trs=False, *, update_period=3600.):
    def d(hours):return FixedWindowDefinition(jnp.array(hours*3600.),
        jnp.array(update_period),jnp.array(int(hours*3600/update_period),jnp.int32))
    extra=TRSHistoryDefinitions(d(5),d(7),d(9),d(11)) if trs else None
    return PatchHistoryDefinitions(d(24),d(4),d(12),extra)


@pytest.mark.parametrize('trs',(False,True))
def test_source_create_history_defaults_and_clock_offsets(trs):
    out=jax.jit(lambda:initialize_patch_histories(definitions(trs),3,10800.))()
    assert out.valid
    s=out.state
    assert s.temperature.mean==288.15 and s.temperature.index==3
    assert s.temperature.current_mean==288.15*3./24.
    assert jnp.all(s.water_stress.mean==1.) and jnp.all(s.water_stress.index==3)
    assert s.acclimation.mean==288.15 and s.acclimation.index==1
    assert s.longterm.mean==288.15 and s.longterm.index==1
    if trs:
        assert s.trs.seedling_layer_par.mean==5. and s.trs.seedling_layer_par.index==3
        assert s.trs.mortality_par.mean==5. and s.trs.mortality_par.index==1
        np.testing.assert_array_equal(s.trs.moisture_deficit.mean,jnp.zeros(3))
        np.testing.assert_array_equal(s.trs.emergence_smp.mean,jnp.full(3,-26652.))
    else:assert s.trs is None


@pytest.mark.parametrize('trs',(False,True))
def test_copy_transfers_donor_clock_and_fusion_uses_independent_ema_clock(trs):
    defs=definitions(trs)
    a=initialize_patch_histories(defs,3,10800.).state
    b=initialize_patch_histories(defs,3,10800.).state
    b=b._replace(acclimation=update_exponential(update_exponential(b.acclimation,300.).state,310.).state)
    result=jax.jit(fuse_patch_histories)(a,b,.4)
    assert result.valid and result.state.acclimation.index==3
    np.testing.assert_allclose(result.state.acclimation.mean,.4*a.acclimation.mean+.6*b.acclimation.mean,rtol=2e-15)
    # Copy allows different fixed-window positions and retains donor's full clocks.
    b=b._replace(temperature=update_fixed_window(b.temperature,300.).state)
    copied=jax.jit(copy_patch_histories)(a,b)
    assert copied.valid and copied.state.temperature.index==4
    jax.tree.map(np.testing.assert_array_equal,copied.state,b)
    failed=fuse_patch_histories(a,b,.4)
    assert not failed.valid
    jax.tree.map(np.testing.assert_array_equal,failed.state,a)


def test_midnight_fixed_history_retains_recipient_while_initialized_ema_averages():
    a=initialize_patch_histories(definitions(),3,0.).state
    b=a._replace(temperature=a.temperature._replace(mean=jnp.array(320.)),
        acclimation=update_exponential(a.acclimation,320.).state)
    out=fuse_patch_histories(a,b,.25)
    assert out.valid and out.state.temperature.mean==a.temperature.mean
    np.testing.assert_allclose(out.state.acclimation.mean,.25*a.acclimation.mean+.75*b.acclimation.mean,rtol=2e-15)


def test_real_patch_pair_fuses_complete_histories_and_rolls_back_on_late_pft_clock_failure():
    a,b=inputs()
    histories=initialize_patch_histories(definitions(True),3,10800.).state
    other=histories._replace(longterm=update_exponential(histories.longterm,300.).state)
    a=a._replace(extra={'histories':histories});b=b._replace(extra={'histories':other})
    def extra(a,b,p,w):
        out=fuse_patch_histories(a.extra['histories'],b.extra['histories'],w)
        return FusionExtra({'histories':out.state},out.valid)
    out=jax.jit(lambda a,b:fuse_patch_pair(a,b,pft_capacity=3,extra_fusion=extra))(a,b)
    assert out.valid and out.recipient.extra['histories'].longterm.index==2
    np.testing.assert_allclose(out.recipient.extra['histories'].longterm.mean,
        .4*histories.longterm.mean+.6*other.longterm.mean,rtol=2e-15)
    bad=other._replace(trs=other.trs._replace(seedling_layer_par=other.trs.seedling_layer_par._replace(index=jnp.array(4,jnp.int32))))
    donor=b._replace(extra={'histories':bad})
    failed=fuse_patch_pair(a,donor,pft_capacity=3,extra_fusion=extra)
    assert not failed.valid
    jax.tree.map(np.testing.assert_array_equal,failed.recipient,a)
    jax.tree.map(np.testing.assert_array_equal,failed.donor,donor)


def test_history_weight_reverse_derivative_does_not_touch_nan_extrema():
    a=initialize_patch_histories(definitions(True),3,10800.).state
    b=a._replace(longterm=update_exponential(a.longterm,320.).state)
    derivative=jax.jit(jax.grad(lambda w:fuse_patch_histories(a,b,w).state.longterm.mean))(.4)
    np.testing.assert_allclose(derivative,a.longterm.mean-b.longterm.mean,rtol=1e-15)
    assert jnp.isfinite(derivative)


def test_record_temperature_updates_complete_fixed_window_and_keep_inactive_patch_history():
    from gpu_ctsm.demography.patch_history import update_patch_temperature_histories

    first = initialize_patch_histories(definitions(), 3, 23. * 3600.).state
    patches = jax.tree.map(lambda x: jnp.stack((x, x)), first)
    result = jax.jit(update_patch_temperature_histories)(
        patches, jnp.array([300., jnp.nan]), active=jnp.array([True, False]))
    assert result.valid
    assert result.state.temperature.index[0] == 0
    np.testing.assert_allclose(result.state.temperature.mean[0], (23. * 288.15 + 300.) / 24.)
    np.testing.assert_allclose(result.state.acclimation.mean[0], (288.15 + 300.) / 2.)
    unchanged = jax.tree.map(lambda x: x[1], result.state)
    jax.tree.map(np.testing.assert_array_equal, unchanged, first)
    jax.tree.map(np.testing.assert_array_equal, result.state.water_stress, patches.water_stress)


def test_accepted_pft_water_stress_completes_daily_history():
    from gpu_ctsm.demography.patch_history import update_patch_temperature_histories

    history = initialize_patch_histories(definitions(), 3, 23. * 3600.).state
    stress = jnp.array([.2, .5, .8])
    result = jax.jit(lambda x: update_patch_temperature_histories(
        history, 300., water_stress=x))(stress)
    assert result.valid
    np.testing.assert_allclose(result.state.water_stress.mean, (23. + stress) / 24.)
    assert not update_patch_temperature_histories(history, 300., water_stress=stress * 2).valid


def test_saturated_water_stress_window_stays_in_fraction_domain():
    from gpu_ctsm.demography.patch_history import update_patch_temperature_histories

    first = initialize_patch_histories(definitions(update_period=1800.), 2, 0.).state
    history = jax.tree.map(lambda x: x[None], first)
    stress = jnp.ones(history.water_stress.mean.shape)
    for _ in range(48):
        result = update_patch_temperature_histories(
            history, jnp.array([300.]), active=jnp.array([True]),
            water_stress=stress)
        assert result.valid
        history = result.state
    # The half-hour weighted window sums to one ulp above one for saturated
    # input; the reported btran mean must remain a fraction for mortality.
    np.testing.assert_array_equal(history.water_stress.mean, stress)
