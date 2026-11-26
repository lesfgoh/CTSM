import jax
jax.config.update("jax_enable_x64", True)

from gpu_ctsm.driver.spinup import cheng_cycles, begin_cheng_evaluation


def test_confirmed_experiment_schedule():
    cycles = cheng_cycles()
    assert len(cycles) == 10
    assert sum(c.model_stop_year - c.model_start_year for c in cycles if c.phase == 'spinup') == 126
    assert (cycles[0].model_start_year, cycles[-1].model_start_year, cycles[-1].model_stop_year) == (2003,2129,2143)
    assert cycles[-1].phase == 'evaluation'
    assert all(a.model_stop_year == b.model_start_year for a,b in zip(cycles, cycles[1:]))
    assert all((c.forcing_start_year, c.forcing_stop_year) == (2003,2017) for c in cycles)


def test_evaluation_preserves_the_accepted_ninth_cycle_state():
    from types import SimpleNamespace
    import numpy as np
    import pytest
    from gpu_ctsm.driver.replay import ReplayCheckpoint

    start = 126 * 365 * 86400
    count = start // 1800
    model = SimpleNamespace(site=SimpleNamespace(clock=SimpleNamespace(step=count)),
                            carbon_phase=SimpleNamespace(records=count))
    spinup = ReplayCheckpoint(model, None, count)
    months = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    bounds = start + np.cumsum([0] + months * 14) * 86400
    evaluation = begin_cheng_evaluation(spinup, 1800, bounds, {"GPP": 0.})
    assert evaluation.model is model
    assert evaluation.records == count and evaluation.monthly.next_time == start
    np.testing.assert_array_equal(evaluation.monthly.coverage, 0.)
    with pytest.raises(ValueError, match="nine-cycle"):
        begin_cheng_evaluation(spinup._replace(records=count - 1), 1800, bounds, {"GPP": 0.})


def test_experiment_publishes_ninth_cycle_before_evaluation(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from gpu_ctsm.driver import cheng_records
    from gpu_ctsm.driver.monthly import accumulate_monthly
    from gpu_ctsm.driver.replay import ReplayCheckpoint, ReplayRecord
    from gpu_ctsm.driver.spinup import run_cheng_experiment

    dt = 1800
    cycle_records = 14 * 365 * 86400 // dt
    boundary = 9 * cycle_records
    forcing = SimpleNamespace(time=np.arange(cycle_records), metadata={"record_seconds": dt})
    inputs = SimpleNamespace(cycles=cheng_cycles(), forcing=forcing)
    months = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    bounds = boundary * dt + np.cumsum([0] + months * 14) * 86400

    def model(index):
        return SimpleNamespace(site=SimpleNamespace(clock=SimpleNamespace(step=index)),
                               carbon_phase=SimpleNamespace(records=index))

    def chunks(inputs, prepared, first, stop, **options):
        numbers = np.arange(first, stop)
        yield ReplayRecord(numbers, numbers * dt, (numbers + 1) * dt)

    def advance(state, record):
        monthly = state.monthly
        if monthly is not None:
            result = accumulate_monthly(monthly, record.start, record.stop,
                                        {"GPP": 1.}, accepted=True)
            assert result.valid
            monthly = result.state
        return ReplayCheckpoint(model(state.records + 1), monthly, state.records + 1), True

    monkeypatch.setattr(cheng_records, "iter_cheng_record_chunks", chunks)
    boundaries = []
    initial = ReplayCheckpoint(model(boundary - 1), None, boundary - 1)
    final, complete = run_cheng_experiment(inputs, None, initial, advance, bounds, {"GPP": 0.},
        chunk_size=2, coupler="lilac", stop_record=boundary + 1,
        on_cycle=lambda cycle, state: boundaries.append((cycle.index, state)))
    assert complete and final.records == boundary + 1
    assert len(boundaries) == 1 and boundaries[0][0] == 8
    assert boundaries[0][1].records == boundary and boundaries[0][1].monthly is None
    assert final.monthly.coverage[0] == dt
