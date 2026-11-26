"""Explicit application policy for source surface soil fields, outside JIT."""
from dataclasses import dataclass
import jax
import numpy as np

from ..biogeophys.soil_grid import surface_input_interfaces,map_layer_properties
from ..biogeophys.soil_hydraulics import SoilHydraulics,hydraulics_valid


@dataclass(frozen=True)
class MappedSoil:
    hydraulics: SoilHydraulics
    texture: dict
    valid: jax.Array
    metadata: dict


def map_site_soil(site,grid,*,depth_convention,ksat_units,method,deep_policy):
    """Map source properties only after the caller chooses depth and unit policy.

    The surface KSAT unit label is unreliable. ksat_units='mm/s' explicitly
    interprets numeric values; 'm/s' converts by 1000. No unit is guessed.
    Deep repetition is an explicit exploratory choice, not a bedrock model.
    Ensemble perturbations are not applied by this adapter.
    """
    if depth_convention!='legacy_exponential_surface':
        raise ValueError('supported depth_convention is legacy_exponential_surface')
    if ksat_units not in ('mm/s','m/s'):
        raise ValueError('ksat_units must explicitly be mm/s or m/s')
    edges=surface_input_interfaces(site.metadata['soil_layers'])
    mapped={key:map_layer_properties(value,edges,grid,method=method,deep_policy=deep_policy)
            for key,value in site.soil.items()}
    scale=1. if ksat_units=='mm/s' else 1000.
    hydro=SoilHydraulics(mapped['WATSAT'].values,mapped['KSAT'].values*scale,
                         mapped['SUCSAT'].values,mapped['BSW'].values)
    valid=grid.valid&hydraulics_valid(hydro)
    for result in mapped.values():valid=valid&result.valid
    return MappedSoil(hydro,{key:mapped[key].values for key in ('PCT_SAND','PCT_CLAY','ORGANIC')},valid,
        dict(source=site.metadata,depth_convention=depth_convention,ksat_interpretation=ksat_units,
             output_ksat_units='mm/s',sucsat_units='mm',mapping=method,deep_policy=deep_policy,
             initial_state=False,ensemble_parameters_applied=False,
             target_centers_m=np.asarray(grid.centers).tolist(),
             target_interfaces_m=np.asarray(grid.interfaces).tolist(),
             source_interfaces_m=np.asarray(edges).tolist()))
