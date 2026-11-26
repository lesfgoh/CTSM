"""Map monotone replay record numbers to centered Panama forcing."""
from typing import NamedTuple

import jax
import numpy as np

from .radiation_clock import albedo_schedule
from .replay import ReplayRecord


class ChengRecordPayload(NamedTuple):
    forcing: object
    next_forcing: object
    time_of_day: np.ndarray  # source step-end time, archive clock
    day_of_year: np.ndarray
    model_year: np.ndarray
    doalb: np.ndarray


def iter_cheng_record_chunks(inputs, prepared, first, stop, *, chunk_size, coupler,
                             atmospheric_calendar=None):
    """Yield bounded replay chunks for the half-open absolute record range.

    A NUOPC calendar callback receives (first, count) for each chunk and
    returns the two atmospheric arrays used by `cheng_record_chunk`.
    """
    if (not isinstance(first, int) or not isinstance(stop, int)
            or not isinstance(chunk_size, int) or first < 0 or stop <= first
            or chunk_size < 1):
        raise ValueError("positive chunk size and nonempty replay range required")
    if coupler == "nuopc" and atmospheric_calendar is None:
        raise ValueError("NUOPC replay requires an atmospheric calendar")
    if inputs.cycles and stop > inputs.forcing.time.size * len(inputs.cycles):
        raise ValueError("replay range exceeds the historical experiment")
    source = _record_source(inputs, prepared)
    if not inputs.cycles and (first < source[2] or stop >= source[2] + source[3]):
        raise ValueError("diagnostic forcing must include the range and its look-ahead")
    for index in range(first, stop, chunk_size):
        count = min(chunk_size, stop - index)
        calendar = (None, None) if atmospheric_calendar is None else atmospheric_calendar(index, count)
        yield _record_chunk(source, inputs.cycles, index, count, coupler,
                            nextsw_cday=calendar[0], caldayp1=calendar[1])


def cheng_record_chunk(inputs, prepared, first, count, *, coupler,
        nextsw_cday=None, caldayp1=None):
    """Build a bounded scan chunk with look-ahead across cycle boundaries.

    Record numbers are zero-based from 2003-01-01. A diagnostic forcing
    subset uses the same absolute record numbers and needs a look-ahead
    record in the subset. The caller selects the coupler rule explicitly.
    Offline LILAC can derive its calendar inputs from the land clock; NUOPC
    requires its atmospheric next-shortwave calendar inputs.
    """
    if (not isinstance(first, int) or not isinstance(count, int)
            or first < 0 or count < 1):
        raise ValueError("nonnegative first record and positive chunk length required")
    return _record_chunk(_record_source(inputs, prepared), inputs.cycles, first, count,
                         coupler, nextsw_cday=nextsw_cday, caldayp1=caldayp1)


def _record_source(inputs, prepared):
    fields = prepared.fields
    centers = inputs.forcing.time
    dt = inputs.forcing.metadata["record_seconds"]
    if not np.array_equal(fields.time, centers):
        raise ValueError("prepared forcing and archive centers must agree; use FP64 for replay")
    offset = int((centers[0] - dt / 2) / dt)
    if offset * dt + dt / 2 != centers[0]:
        raise ValueError("forcing centers must align with the replay clock")
    return fields, dt, offset, len(centers)


def _record_chunk(source, cycles, first, count, coupler, *, nextsw_cday, caldayp1):
    fields, dt, offset, size = source
    if cycles:
        if first + count > size * len(cycles):
            raise ValueError("chunk exceeds the historical experiment")
        index = np.arange(first, first + count, dtype=np.int64) % size
        following = (index + 1) % size
    else:
        if first < offset or first + count >= offset + size:
            raise ValueError("diagnostic forcing must include the chunk and its look-ahead")
        index = np.arange(first - offset, first - offset + count, dtype=np.int64)
        following = index + 1

    start = np.arange(first, first + count, dtype=np.int64) * dt
    stop = start + dt
    day = start // 86400
    if nextsw_cday is None and caldayp1 is None and coupler == "lilac":
        nextsw_cday = 1. + (stop % (365 * 86400)) / 86400.
        caldayp1 = 1. + ((stop + dt) % (365 * 86400)) / 86400.
    if np.shape(nextsw_cday) != (count,) or np.shape(caldayp1) != (count,):
        raise ValueError("one pair of coupler calendar inputs per replay record required")
    schedule = albedo_schedule(np.arange(first + 1, first + count + 1),
        nextsw_cday, caldayp1, coupler=coupler)
    if not np.all(schedule.valid):
        raise ValueError("invalid replay albedo schedule")
    payload = ChengRecordPayload(
        jax.tree.map(lambda x: x[index], fields),
        jax.tree.map(lambda x: x[following], fields),
        (stop % 86400).astype(np.int32),
        (day % 365 + 1).astype(np.int32),
        (2003 + day // 365).astype(np.int32),
        np.asarray(schedule.doalb),
    )
    return ReplayRecord(payload, start, stop)
