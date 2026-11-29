"""Host-side NetCDF reader for the supplied single-site hourly meteorology.

Optional netCDF4 dependency is imported only when reading. No file operations
occur inside JAX kernels. Times are seconds on a 365-day calendar since
2003-01-01; clock basis remains unspecified until a driver policy is selected.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REFERENCE_UNITS='seconds since 2003-01-01 00:00:00'
_FIELDS={'TBOT':('temperature',{'k'}),'PSRF':('pressure',{'pa'}),
         'QBOT':('specific_humidity',{'kg/kg','kgkg-1'}),'WIND':('wind',{'m/s','ms-1'}),
         'FSDS':('shortwave',{'w/m2','wm-2'}),'PRECTmms':('precipitation',{'mm/s','mms-1'})}


@dataclass(frozen=True)
class ForcingSeries:
    time: np.ndarray
    fields: dict[str,np.ndarray]
    latitude: float
    longitude: float
    metadata: dict


def _values(variable,name):
    values=np.ma.asarray(variable[:])
    if np.any(np.ma.getmaskarray(values)):
        raise ValueError(f'{name} contains missing values')
    values=np.asarray(values,dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f'{name} contains nonfinite values')
    return values


def _unit(variable,allowed,name):
    unit=getattr(variable,'units','').replace(' ','').lower()
    if unit not in allowed:
        raise ValueError(f'{name}: unsupported units {getattr(variable,"units",None)!r}')


def vapor_pressure_from_rh(temperature, relative_humidity):
    """Tetens saturation pressure (Pa), scaled by archived percent RH."""
    celsius = np.asarray(temperature) - 273.15
    return (np.asarray(relative_humidity) / 100 * 610.78
            * np.exp(17.2694 * celsius / (celsius + 237.3)))


def load_forcing(paths, *, humidity_from_rh=False) -> ForcingSeries:
    """Read consecutive complete hourly records with half-hour center times.

    Files may have different time origins; dates are decoded and rebased.
    Float32 timestamp roundoff up to one second is snapped to hourly centers.
    Duplicate/gapped records, wrong calendars/units, multiple cells, masked
    data and invalid physical values are rejected. No implicit gap filling.
    """
    from netCDF4 import Dataset,date2num,num2date
    paths=sorted(Path(p) for p in paths)
    if not paths:
        raise ValueError('no forcing files supplied')
    blocks=[];times=[];site=None;metadata=[]
    for path in paths:
        with Dataset(path) as ds:
            calendar=getattr(ds['time'],'calendar','')
            if calendar not in ('noleap','365_day'):
                raise ValueError(f'{path.name}: expected a noleap/365_day calendar')
            dates=num2date(_values(ds['time'],'time'),ds['time'].units,calendar=calendar,
                          only_use_cftime_datetimes=True)
            seconds=np.asarray(date2num(dates,REFERENCE_UNITS,calendar='noleap'),dtype=np.float64)
            snapped=np.rint((seconds-1800.)/3600.)*3600.+1800.
            if np.any(np.abs(seconds-snapped)>1.):
                raise ValueError(f'{path.name}: time is not centered on hourly intervals')
            coordinates=tuple(float(_values(ds[n],n).reshape(-1)[0]) for n in ('LATIXY','LONGXY'))
            if any(ds[n].size!=1 for n in ('LATIXY','LONGXY','ZBOT')):
                raise ValueError('only single-site forcing is supported')
            coordinates=(coordinates[0],(coordinates[1]+180.)%360.-180.)
            if site is not None and not np.allclose(coordinates,site,rtol=0.,atol=1e-5):
                raise ValueError('forcing site changes between files')
            site=coordinates
            fields={}
            for name,(target,units) in _FIELDS.items():
                variable=ds[name]
                _unit(variable,units,name)
                if variable.dimensions[0]!='time' or variable.shape[0]!=len(seconds) or int(np.prod(variable.shape[1:]))!=1:
                    raise ValueError(f'{name}: expected time by one site')
                fields[target]=_values(variable,name).reshape(len(seconds))
            if humidity_from_rh:
                rh = ds['RH']
                _unit(rh, {'%'}, 'RH')
                if rh.dimensions != ds['TBOT'].dimensions or rh.shape != ds['TBOT'].shape:
                    raise ValueError('RH must match the temperature grid')
                relative = _values(rh, 'RH').reshape(len(seconds))
                vapor = vapor_pressure_from_rh(fields['temperature'], relative)
                pressure = fields['pressure']
                if np.any((relative < 0.) | ~np.isfinite(vapor) | (vapor >= pressure)):
                    raise ValueError('invalid RH-derived vapor pressure')
                fields['specific_humidity'] = .622 * vapor / (pressure - .378 * vapor)
            _unit(ds['ZBOT'],{'m'},'ZBOT')
            height=float(_values(ds['ZBOT'],'ZBOT').reshape(-1)[0])
            fields['height']=np.full(len(seconds),height)
            if np.any(fields['temperature']<=0.) or np.any(fields['pressure']<=0.) or height<=0.:
                raise ValueError('temperature, pressure and forcing height must be positive')
            for name in ('wind','shortwave','precipitation','specific_humidity'):
                if np.any(fields[name]<0.):
                    raise ValueError(f'{name} contains negative values')
            if np.any(fields['specific_humidity']>=1.):
                raise ValueError('specific humidity must be below one')
            blocks.append(fields);times.append(snapped)
            metadata.append(dict(path=str(path.resolve()),time_units=ds['time'].units,calendar=calendar,
                                 acknowledgement=getattr(ds,'acknowledgements','')))
    time=np.concatenate(times)
    if not len(time) or (len(time)>1 and not np.all(np.diff(time)==3600.)):
        raise ValueError('forcing records must be nonempty and consecutive without duplicates')
    if not (-90.<=site[0]<=90.):
        raise ValueError('invalid latitude')
    fields={name:np.concatenate([block[name] for block in blocks]) for name in blocks[0]}
    return ForcingSeries(time,fields,*site,dict(files=metadata,calendar='noleap',
        time_units=REFERENCE_UNITS,clock_basis='unspecified',record_seconds=3600,
        time_convention='hourly interval centers',timestamp_snap_tolerance_seconds=1.))


def resample_forcing(series: ForcingSeries,step_seconds,*,state_method) -> ForcingSeries:
    """Subdivide hourly means: fluxes held; states held or linearly interpolated.

    Explicit interval-mean interpretation is a selected offline policy, not
    recovered historical stream metadata. Precipitation and shortwave integrals
    are conserved exactly. Linear states hold endpoint values at outer edges.
    """
    if not isinstance(step_seconds,int) or step_seconds<1 or 3600%step_seconds:
        raise ValueError('step_seconds must be a positive integer divisor of 3600')
    if state_method not in ('hold','linear'):
        raise ValueError('state_method must be hold or linear')
    if series.metadata['record_seconds']!=3600:
        raise ValueError('resampling expects the original hourly archive')
    n=3600//step_seconds
    time=series.time[0]-1800.+step_seconds*(np.arange(len(series.time)*n)+.5)
    fields={}
    for name,values in series.fields.items():
        fields[name]=(np.interp(time,series.time,values)
                      if state_method=='linear' and name in ('temperature','pressure','specific_humidity','wind')
                      else np.repeat(values,n))
    metadata=series.metadata|dict(record_seconds=step_seconds,state_interpolation=state_method,
                                 flux_interpolation='hold hourly interval mean')
    return ForcingSeries(time,fields,series.latitude,series.longitude,metadata)


def recycle_times(model_seconds,*,start_seconds=0.,cycle_years=14):
    """Map advancing model-calendar times to the forcing cycle, no leap days."""
    if cycle_years<1:
        raise ValueError('cycle_years must be positive')
    return start_seconds+np.mod(np.asarray(model_seconds)-start_seconds,cycle_years*365*86400.)
