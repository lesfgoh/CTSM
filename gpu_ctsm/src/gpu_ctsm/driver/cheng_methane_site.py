"""Archived Panama site and pinned mapped coefficients for methane replay."""
from typing import NamedTuple

from ..io.methane import MappedTWS, read_mapped_tws


class ChengMethaneSite(NamedTuple):
    grid_area_km2: float
    latitude: float
    tws: MappedTWS


def read_cheng_methane_site(inputs, parameters, source_mesh, weights):
    """Bind soil methane to the surface-file area and exact ESMF destination."""
    area = inputs.static.metadata["surface_area_km2"]
    if area is None:
        raise ValueError("Panama methane requires a surface AREA in square kilometers")
    forcing = inputs.forcing
    tws = read_mapped_tws(parameters, source_mesh, weights,
        latitude=forcing.latitude, longitude=forcing.longitude)
    return ChengMethaneSite(area, forcing.latitude, tws)
