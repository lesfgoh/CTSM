import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_source_record_runner import setup
from gpu_ctsm.driver.monthly import extend_monthly,initialize_monthly,monthly_means
from gpu_ctsm.driver.replay import (
    ReplayCheckpoint, ReplayRecord, advance_replay_record, demographic_gpp_integral,
    run_replay_chunks,
)
from gpu_ctsm.driver.trajectory import integrate_records


def test_demographic_gpp_uses_absolute_counts_and_masks_unused_slots():
    from types import SimpleNamespace

    patches = SimpleNamespace(active=jnp.array([True, True, False]), cohorts=SimpleNamespace(
        number=jnp.array([[4., 9.], [6., 2.], [99., 99.]]),
        active=jnp.array([[True, False], [True, True], [True, True]])))
    gross = jnp.array([[.001, jnp.nan], [.002, .003], [jnp.nan, jnp.nan]])
    actual = jax.jit(lambda g: demographic_gpp_integral(patches, g, 2.))(gross)
    np.testing.assert_allclose(actual, 11.)


def test_archived_member_comparison_uses_exact_month_bounds():
    from pathlib import Path
    import pytest
    from gpu_ctsm.io.cheng_history import load_cheng_monthly_history, compare_cheng_monthly_history

    path = Path(__file__).parents[1] / "data/reference/Cheng_etal_ELMFATES_1000ensm_clm2h0.nc"
    if not path.is_file():
        pytest.skip("archived Cheng monthly history unavailable")
    reference = load_cheng_monthly_history(path, member_index=0, fields=("GPP", "H2OSOI"))
    assert reference.values["GPP"].shape == (168,)
    assert reference.values["H2OSOI"].shape == (168, 15)
    assert reference.bounds[0] == (2129 - 2003) * 365 * 86400
    duration = np.diff(reference.bounds)
    ledger = initialize_monthly(reference.bounds, {"GPP": 0., "H2OSOI": jnp.zeros(15)}).state
    with pytest.raises(ValueError, match="complete coverage"):
        compare_cheng_monthly_history(reference, ledger, reference.units)
    ledger = ledger._replace(coverage=duration, integrals={
        "GPP": (reference.values["GPP"] + 1.) * duration,
        "H2OSOI": reference.values["H2OSOI"] * duration[:, None],
    })
    errors = compare_cheng_monthly_history(reference, ledger, reference.units)
    np.testing.assert_allclose(errors["GPP"], 1., atol=1e-12)
    np.testing.assert_allclose(errors["H2OSOI"], 0., atol=1e-12)


def test_source_and_monthly_history_commit_atomically_in_scan(monkeypatch, tmp_path):
    from gpu_ctsm.io.checkpoint import load_checkpoint, save_checkpoint

    initial,advance=setup(monkeypatch)
    monthly=initialize_monthly(jnp.array([0.,1800.,3600.]),jnp.zeros(2)).state
    initial=ReplayCheckpoint(initial,monthly,jnp.array(0,jnp.int32))
    journal=lambda out:out.record.interval.integrated_rates.carbon.gross
    def step(state,record):return advance_replay_record(state,record,advance,journal)
    records=ReplayRecord(jnp.array([1800.,3600.]),jnp.array([0.,1800.]),jnp.array([1800.,3600.]))
    out=jax.jit(lambda:integrate_records(initial,records,step,
        lambda out:out.checkpoint.monthly.next_time,jnp.array(0.)))()
    assert out.valid and out.checkpoint.records==2
    assert out.checkpoint.model.site.clock.step==2
    means,complete=monthly_means(out.checkpoint.monthly)
    assert jnp.all(complete)
    np.testing.assert_allclose(means,jnp.tile(jnp.array([.001,.002])/1800.,(2,1)))
    first = step(initial, ReplayRecord(1800., 0., 1800.))
    assert first.committed
    path = tmp_path / "mid-replay.npz"
    manifest = {"experiment": "restart-with-monthly-ledger"}
    save_checkpoint(path, first.checkpoint, manifest)
    restored = load_checkpoint(path, first.checkpoint, manifest)
    resumed = step(restored, ReplayRecord(3600., 1800., 3600.))
    assert resumed.committed
    jax.tree.map(np.testing.assert_array_equal, resumed.checkpoint, out.checkpoint)
    extended = extend_monthly(resumed.checkpoint.monthly, [5400.])
    assert extended.valid
    np.testing.assert_array_equal(extended.state.coverage, [1800., 1800., 0.])
    np.testing.assert_array_equal(extended.state.integrals[:2], resumed.checkpoint.monthly.integrals)
    assert extended.state.next_time == 3600.
    # A physical record can propose success while its history clock is wrong.
    bad=step(initial,ReplayRecord(1800.,0.,1799.))
    assert bad.source.committed and not bad.committed
    jax.tree.map(np.testing.assert_array_equal,bad.checkpoint,initial)


def test_late_source_failure_cannot_publish_monthly_history(monkeypatch):
    initial,advance=setup(monkeypatch,bio_valid=False)
    state=ReplayCheckpoint(initial,initialize_monthly(jnp.array([0.,3600.]),0.).state,jnp.array(0))
    out=advance_replay_record(state,ReplayRecord(1800.,0.,1800.),advance,
        lambda out:out.record.interval.water_input)
    assert not out.committed
    jax.tree.map(np.testing.assert_array_equal,out.checkpoint,state)


def test_spinup_commits_without_evaluation_history(monkeypatch):
    initial, advance = setup(monkeypatch)
    state = ReplayCheckpoint(initial, None, jnp.array(0))
    first = advance_replay_record(state, ReplayRecord(1800., 0., 1800.), advance, None)
    assert first.committed and first.checkpoint.records == 1 and first.monthly is None
    skipped = advance_replay_record(state, ReplayRecord(1800., 1800., 3600.), advance, None)
    assert not skipped.committed
    jax.tree.map(np.testing.assert_array_equal, skipped.checkpoint, state)


def test_replay_host_publishes_complete_chunks_and_stops_on_rejection(monkeypatch):
    initial, model_step = setup(monkeypatch)
    initial = ReplayCheckpoint(initial, None, jnp.array(0))
    records = ReplayRecord(jnp.array([1800., 3600., 5400.]),
                           jnp.array([0., 1800., 3600.]), jnp.array([1800., 3600., 5399.]))
    chunks = [jax.tree.map(lambda x: x[:1], records), jax.tree.map(lambda x: x[1:], records)]
    published = []

    def advance(state, record):
        proposal = advance_replay_record(state, record, model_step, None)
        return proposal.checkpoint, proposal.committed

    prefix, complete = run_replay_chunks(initial, chunks, jax.jit(advance), on_chunk=published.append)
    assert not complete and prefix.records == 2
    assert prefix.model.site.clock.step == 2
    assert len(published) == 1 and published[0].records == 1


def test_archived_biomass_uses_member_pft_map(monkeypatch):
    import pytest

    xr = pytest.importorskip("xarray")
    from gpu_ctsm.io.cheng_history import load_cheng_monthly_history

    edges = np.tile([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], 14)
    edges = 126 * 365 + np.r_[0, np.cumsum(edges)]
    axis = "fates_levagepft"
    data = np.broadcast_to([1., 2., 4., 8.], (168, 2, 1, 4))
    ds = xr.Dataset(
        {
            "time_bounds": (("time", "bounds"), np.column_stack((edges[:-1], edges[1:]))),
            "BIOMASS_AGEPFT": (("time", "sfc", "lndgrid", axis), data,
                               {"cell_methods": "time: mean", "units": "kg C / m2"}),
            "fates_pftmap_levagepft": (("sfc", axis), [[1, 1, 2, 2], [2, 1, 2, 1]]),
        },
        coords={"time": ("time", edges[1:], {"bounds": "time_bounds", "calendar": "365_day",
                                           "units": "days since 2003-01-01 00:00:00"})},
    )
    monkeypatch.setattr(xr, "open_dataset", lambda *args, **kwargs: ds)
    history = load_cheng_monthly_history("unused", member_index=1, fields=["BIOMASS_BY_PFT"])
    np.testing.assert_array_equal(history.values["BIOMASS_BY_PFT"], np.tile([10., 5.], (168, 1)))
    assert history.units["BIOMASS_BY_PFT"] == "kg C / m2"
