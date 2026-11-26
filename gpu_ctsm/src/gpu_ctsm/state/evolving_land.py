"""Land stores and explicit prognostic cover history."""
from typing import NamedTuple
import jax
from .hydrology import WaterCycleState
from .snow_cover import SnowCoverState


class EvolvingLandState(NamedTuple):
    land: WaterCycleState
    cover: SnowCoverState
    previous_snow_drainage: jax.Array  # mm/s from snow-covered area, per column
    unresolved_snow: jax.Array = False  # bool metadata; same physical snow store
    auxiliary: object = None  # explicit non-storage model memory, fixed PyTree shape
    snow_optics: object = None  # optional EvolvingSnowMemory, independent of vegetation auxiliary
