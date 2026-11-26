"""Native cold vertically resolved CENTURY C12/N and methane stores."""
import numpy as np
import jax.numpy as jnp

from ..state.soil_biogeochemistry import (
    SoilBiogeochemistryCheckpoint, SoilBiogeochemistryState,
)
from ..state.soil_nitrogen import SoilNitrogenState
from .methane_storage import cold_water_coupled_methane_checkpoint
from .soil_methane import SoilMethaneCheckpoint


def cold_start_biogeochemistry(centers, initial_stock, initial_cn_ratio,
        initial_stock_depth, *, decomposition_layers, physical_layers):
    """Initialize concentrations using the native strict center-depth cutoff.

    Follow SoilBiogeochemCarbonStateType and SoilBiogeochemNitrogenStateType
    InitCold. Stock, C:N and depth come from the selected cascade parameters.
    Layer centers include the full allocated decomposition axis.
    """
    z, stock, cn = (np.asarray(value, dtype=np.float64)
        for value in (centers, initial_stock, initial_cn_ratio))
    if (z.ndim != 1 or not isinstance(decomposition_layers, int)
            or not 1 <= decomposition_layers <= z.size
            or not isinstance(physical_layers, int) or physical_layers < 1
            or stock.shape != (6,) or cn.shape != (6,)):
        raise ValueError("explicit layer capacities and six CENTURY pools required")
    if (not np.all(np.isfinite(z) & (z > 0.)) or np.any(np.diff(z) <= 0.)
            or not np.all(np.isfinite(stock) & (stock >= 0.))
            or not np.all(np.isfinite(cn) & (cn > 0.))
            or not np.isscalar(initial_stock_depth)
            or not np.isfinite(initial_stock_depth) or initial_stock_depth < 0.):
        raise ValueError("invalid cold soil stock, C:N ratio or depth")
    initialized = (np.arange(z.size) < decomposition_layers) & (z < initial_stock_depth)
    carbon = jnp.asarray(np.where(initialized[:, None], stock, 0.))
    zero = jnp.zeros(z.size, dtype=carbon.dtype)
    nitrogen = SoilNitrogenState(carbon / cn, zero, zero)
    soil = SoilBiogeochemistryCheckpoint(SoilBiogeochemistryState(carbon, nitrogen), zero, zero)
    return SoilMethaneCheckpoint(soil, cold_water_coupled_methane_checkpoint(
        physical_layers, dtype=carbon.dtype))
