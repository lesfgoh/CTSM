"""Leaf, canopy, energy and water physics: pure JAX numerical kernels."""

from . import leaf, photosynthesis, rates, canopy, canopy_profiles, aerodynamics, canopy_energy, surface_layer, soil_grid, soil_hydraulics, soil_thermal, soil_water, soil_surface

__all__ = ["leaf", "photosynthesis", "rates", "canopy", "canopy_profiles", "aerodynamics", "canopy_energy", "surface_layer", "soil_grid", "soil_hydraulics", "soil_thermal", "soil_water", "soil_surface"]

from . import canopy_hydrology, surface_water, aquifer, phase_change, soil_phase, snow

__all__ += ["canopy_hydrology", "surface_water", "aquifer", "phase_change", "soil_phase", "snow"]

from . import snow_layers
__all__ += ["snow_layers"]

from . import soil_domain, groundwater
__all__ += ["soil_domain", "groundwater"]
