"""Confirmed Cheng experiment schedule, independent of numerical timestep."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ForcingCycle:
    index: int
    phase: str
    model_start_year: int
    model_stop_year: int  # exclusive
    forcing_start_year: int = 2003
    forcing_stop_year: int = 2017  # exclusive


def cheng_cycles() -> tuple[ForcingCycle, ...]:
    """Nine 14-year spin-up cycles then evaluation; all use a 365-day calendar.

    Cold-start state is required before cycle zero. This schedule does not
    supply the unavailable ELM initialization defaults or execute spin-up.
    """
    return tuple(ForcingCycle(i, "spinup" if i < 9 else "evaluation",
                             2003 + 14 * i, 2003 + 14 * (i + 1))
                 for i in range(10))


def begin_cheng_evaluation(spinup, record_seconds, reference_bounds, history_template):
    """Attach the evaluation ledger to the accepted 2129 checkpoint."""
    import numpy as np
    from .monthly import initialize_monthly

    first, *_, evaluation = cheng_cycles()
    start = (evaluation.model_start_year - first.model_start_year) * 365 * 86400
    stop = (evaluation.model_stop_year - first.model_start_year) * 365 * 86400
    if not isinstance(record_seconds, int) or record_seconds <= 0 or start % record_seconds:
        raise ValueError("record interval must divide the spinup duration")
    records = start // record_seconds
    if (spinup.monthly is not None or int(spinup.records) != records
            or int(spinup.model.site.clock.step) != records
            or int(spinup.model.carbon_phase.records) != records):
        raise ValueError("evaluation requires the accepted nine-cycle checkpoint")
    bounds = np.asarray(reference_bounds, dtype=np.float64)
    days = np.tile([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], 14)
    expected = start + np.cumsum(np.insert(days, 0, 0)) * 86400
    if expected[-1] != stop or not np.array_equal(bounds, expected):
        raise ValueError("evaluation requires the 168 archived monthly intervals")
    monthly = initialize_monthly(bounds, history_template)
    if not bool(monthly.valid) or not np.array_equal(monthly.state.bounds, bounds):
        raise ValueError("evaluation requires exact monthly bounds in FP64")
    return spinup._replace(monthly=monthly.state)


def run_cheng_experiment(inputs, prepared, initial, advance, reference_bounds, history_template,
                         *, chunk_size, coupler, stop_record=None, atmospheric_calendar=None,
                         on_chunk=None, on_cycle=None):
    """Run or resume the confirmed experiment using the configured forward record step.

    The cycle callback receives the accepted checkpoint before any evaluation
    ledger is attached, so the ninth call can save the exact 2129 spinup state.
    """
    import numpy as np
    from .cheng_records import iter_cheng_record_chunks
    from .replay import run_replay_chunks

    cycles = cheng_cycles()
    if inputs.cycles != cycles:
        raise ValueError("historical execution requires the complete Cheng forcing archive")
    timestep = int(inputs.forcing.metadata["record_seconds"])
    cycle_records = inputs.forcing.time.size
    if cycle_records * timestep != (cycles[0].model_stop_year - cycles[0].model_start_year) * 365 * 86400:
        raise ValueError("forcing record count does not cover one complete cycle")
    total = len(cycles) * cycle_records
    end = total if stop_record is None else stop_record
    first = int(initial.records)
    if not isinstance(end, int) or not 0 <= first <= end <= total:
        raise ValueError("invalid historical replay record range")
    if (int(initial.model.site.clock.step) != first
            or int(initial.model.carbon_phase.records) != first):
        raise ValueError("historical checkpoint counters disagree")
    evaluation_start = (len(cycles) - 1) * cycle_records
    if initial.monthly is not None:
        if (first < evaluation_start or float(initial.monthly.next_time) != first * timestep
                or not np.array_equal(initial.monthly.bounds, reference_bounds)):
            raise ValueError("evaluation history does not match its restart position")
    elif first > evaluation_start:
        raise ValueError("an evaluation restart requires its accepted monthly ledger")

    state = initial
    for cycle in cycles[first // cycle_records:]:
        cycle_stop = (cycle.index + 1) * cycle_records
        if first == end:
            break
        if cycle.phase == "evaluation" and state.monthly is None:
            state = begin_cheng_evaluation(state, timestep, reference_bounds, history_template)
        stop = min(cycle_stop, end)
        chunks = iter_cheng_record_chunks(inputs, prepared, first, stop, chunk_size=chunk_size,
            coupler=coupler, atmospheric_calendar=atmospheric_calendar)
        state, complete = run_replay_chunks(state, chunks, advance, on_chunk=on_chunk)
        if not complete:
            return state, False
        if stop == cycle_stop and on_cycle is not None:
            on_cycle(cycle, state)
        first = stop
    return state, True
