"""Single-site surface/domain and parameter-table readers; no cold-start state."""
from dataclasses import dataclass, field
from pathlib import Path
import csv
import numpy as np

from .forcing import _values


@dataclass(frozen=True)
class SiteStatic:
    latitude: float
    longitude: float
    land_fraction: float
    soil: dict[str,np.ndarray]
    monthly_vegetation: dict[str,np.ndarray]
    metadata: dict
    soil_color: int | None = None
    soil_color_classes: int | None = None
    topography: dict[str, float] = field(default_factory=dict)


def load_site_static(surface_path,domain_path) -> SiteStatic:
    """Preserve source layers/units and monthly PFT fields without remapping.

    Hydraulic fields remain on the input soil grid. KSAT's supplied units are
    'unitless'; applying mm/s or mapping to the host's 15 levels requires a
    documented later model adapter. Monthly surface PFTs are not FATES cohorts.
    """
    from netCDF4 import Dataset
    soil_names=('PCT_SAND','PCT_CLAY','ORGANIC','KSAT','BSW','WATSAT','SUCSAT')
    monthly_names=('MONTHLY_LAI','MONTHLY_SAI','MONTHLY_HEIGHT_TOP','MONTHLY_HEIGHT_BOT')
    with Dataset(domain_path) as domain,Dataset(surface_path) as surface:
        if domain['xc'].size!=1 or surface['LATIXY'].size!=1:
            raise ValueError('only one-site surface/domain files are supported')
        lat=float(_values(surface['LATIXY'],'LATIXY').item())
        lon=(float(_values(surface['LONGXY'],'LONGXY').item())+180.)%360.-180.
        dlat=float(_values(domain['yc'],'yc').item())
        dlon=(float(_values(domain['xc'],'xc').item())+180.)%360.-180.
        if not np.allclose([lat,lon],[dlat,dlon],atol=1e-3,rtol=0.):
            raise ValueError('surface and domain coordinates disagree')
        fraction=float(_values(domain['frac'],'frac').item())
        if float(_values(domain['mask'],'mask').item())!=1. or not (0.<fraction<=1.):
            raise ValueError('site must be an active land cell')
        soil={name:_values(surface[name],name).reshape(-1) for name in soil_names}
        lengths={len(values) for values in soil.values()}
        if len(lengths)!=1:
            raise ValueError('inconsistent input soil-layer counts')
        monthly={name:np.ma.asarray(surface[name][:],dtype=np.float64).filled(np.nan)[...,0]
                 for name in monthly_names}
        if any(a.ndim!=2 or a.shape[0]!=12 for a in monthly.values()):
            raise ValueError('monthly vegetation must have month by surface-PFT axes')
        units={name:getattr(surface[name],'units',None) for name in (*soil_names,*monthly_names)}
        optical_names=('SOIL_COLOR','mxsoil_color')
        present=[name in surface.variables for name in optical_names]
        color=classes=None
        if any(present):
            if not all(present):raise ValueError('SOIL_COLOR and mxsoil_color must be supplied together')
            raw=[_values(surface[name],name) for name in optical_names]
            if any(x.size!=1 or not np.isfinite(x).all() or not np.equal(x,np.floor(x)).all() for x in raw):
                raise ValueError('soil color and class count must be finite single-site integers')
            color,classes=[int(x.item()) for x in raw]
            if classes not in (8,20) or not 1<=color<=classes:raise ValueError('unsupported soil color/class count')
        topography = {}
        for name, unit in {"TOPO": "m", "SLOPE": "degrees", "STD_ELEV": "m",
                           "FMAX": "unitless"}.items():
            if name not in surface.variables:
                continue
            variable = surface[name]
            value = _values(variable, name)
            if value.size != 1 or getattr(variable, "units", None) != unit:
                raise ValueError(f"{name}: expected a single site value in {unit}")
            topography[name] = float(value.item())
            units[name] = unit
        if (topography.get("SLOPE", 0.) < 0.
                or topography.get("STD_ELEV", 0.) < 0.
                or not 0. <= topography.get("FMAX", 0.) <= 1.):
            raise ValueError("invalid surface topography")
        surface_area = None
        if "AREA" in surface.variables:
            variable = surface["AREA"]
            value = _values(variable, "AREA")
            if (value.size != 1 or getattr(variable, "units", None) != "km^2"
                    or value.item() <= 0.):
                raise ValueError("AREA: expected a positive single-site value in km^2")
            surface_area = float(value.item())
        metadata=dict(surface_path=str(Path(surface_path).resolve()),domain_path=str(Path(domain_path).resolve()),
            units=units,soil_layers=next(iter(lengths)),initial_state=False,
            surface_area_km2=surface_area,
            domain_area=float(_values(domain['area'],'area').item()),domain_area_units=getattr(domain['area'],'units',None),
            hydraulic_mapping='unresolved: retain source units/layers',
            vegetation_mapping='monthly surface PFTs; not FATES cohort/patch initialization',
            ground_optics_mapping='source soil color table' if color is not None else 'unresolved: missing soil color/class count')
    return SiteStatic(lat,lon,fraction,soil,monthly,metadata,color,classes,topography)


@dataclass(frozen=True)
class ParameterTable:
    names: tuple[str,...]
    values: np.ndarray
    unresolved: tuple[str,...]
    metadata: dict


def load_parameter_table(path) -> ParameterTable:
    """Read the value-preserving corrected 38-column CSV without guessing order."""
    with Path(path).open(newline='') as stream:
        rows=list(csv.reader(stream))
    names=tuple(rows[0]) if rows else ()
    if len(names)!=38 or len(set(names))!=38:
        raise ValueError('expected 38 unique parameter names; use the corrected-header CSV')
    if not rows[1:] or any(len(row)!=38 for row in rows[1:]):
        raise ValueError('parameter rows must contain exactly 38 values')
    values=np.asarray(rows[1:],dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError('parameter table contains nonfinite values')
    unresolved=tuple(name for name in names if 'or_' in name or 'fmax_or_slope' in name)
    return ParameterTable(names,values,unresolved,dict(path=str(Path(path).resolve()),
        member_ids='positional only; history alignment unconfirmed',
        root_pair_labels='conventional order; forward-equivalent when swapped',
        model_application_ready=not bool(unresolved)))
