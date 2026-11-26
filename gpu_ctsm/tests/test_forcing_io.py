from pathlib import Path
import csv
import numpy as np
import pytest
netcdf=pytest.importorskip('netCDF4')

from gpu_ctsm.io import load_forcing,resample_forcing,recycle_times,load_site_static,load_parameter_table


def write_forcing(path,*,month=1,year=2003,hours=24,calendar='noleap'):
    with netcdf.Dataset(path,'w') as ds:
        ds.createDimension('time',hours);ds.createDimension('lat',1);ds.createDimension('lon',1)
        t=ds.createVariable('time','f4',('time',));t.units=f'days since {year:04d}-{month:02d}-01 00:00:00';t.calendar=calendar
        t[:]=(np.arange(hours)+.5)/24.
        fields={'TBOT':('K',300.+np.arange(hours)*.1),'PSRF':('Pa',np.full(hours,101325.)),
                'QBOT':('kg/kg',np.full(hours,.015)),'WIND':('m/s',np.full(hours,3.)),
                'FSDS':('W/m2',np.arange(hours)*10.),'PRECTmms':('mm/s',np.full(hours,.001))}
        for name,(units,values) in fields.items():
            v=ds.createVariable(name,'f4',('time','lat','lon'));v.units=units;v[:,0,0]=values
        for name,units,value in [('ZBOT','m',30.),('LATIXY','degrees_north',9.153),('LONGXY','degrees_east',280.1539)]:
            v=ds.createVariable(name,'f8',('lat','lon'));v.units=units;v[:]=value
    return path


def test_month_origins_noleap_and_flux_conservative_resampling(tmp_path):
    jan=write_forcing(tmp_path/'2003-01.nc',hours=31*24)
    feb=write_forcing(tmp_path/'2003-02.nc',month=2,hours=28*24)
    source=load_forcing([feb,jan])
    assert len(source.time)==59*24
    np.testing.assert_array_equal(np.diff(source.time),3600.)
    assert source.time[0]==1800.
    assert source.longitude==pytest.approx(-79.8461)
    sub=resample_forcing(source,1800,state_method='linear')
    assert sub.time[0]==900.
    assert len(sub.time)==len(source.time)*2
    for name in ('precipitation','shortwave'):
        np.testing.assert_allclose(np.sum(sub.fields[name])*1800.,np.sum(source.fields[name])*3600.,rtol=1e-14)
    held=resample_forcing(source,1800,state_method='hold')
    np.testing.assert_array_equal(held.fields['temperature'][::2],source.fields['temperature'])
    assert sub.metadata['state_interpolation']=='linear'
    leap=load_forcing([write_forcing(tmp_path/'2016-02.nc',month=2,year=2016,hours=28*24)])
    assert len(leap.time)==672
    assert leap.metadata['calendar']=='noleap'
    np.testing.assert_allclose(recycle_times(np.array([1800.,126*365*86400.+1800.])),1800.)


def test_reader_rejects_duplicates_calendars_units_and_missing(tmp_path):
    path=write_forcing(tmp_path/'source.nc')
    with pytest.raises(ValueError,match='consecutive'):
        load_forcing([path,path])
    with netcdf.Dataset(path,'a') as ds:ds['PSRF'].units='hPa'
    with pytest.raises(ValueError,match='units'):load_forcing([path])
    with netcdf.Dataset(path,'a') as ds:
        ds['PSRF'].units='Pa';ds['time'].calendar='gregorian'
    with pytest.raises(ValueError,match='calendar'):load_forcing([path])
    with netcdf.Dataset(path,'a') as ds:
        ds['time'].calendar='noleap';ds['TBOT'][0]=np.nan
    with pytest.raises(ValueError,match='nonfinite'):load_forcing([path])
    with pytest.raises(ValueError,match='divisor'):resample_forcing(load_forcing([write_forcing(tmp_path/'valid.nc')]),1000,state_method='hold')


def test_parameter_table_preserves_unresolved_columns(tmp_path):
    path=tmp_path/'parameters.csv'
    names=['fmax_or_slope_col21']+[f'p{i}' for i in range(37)]
    with path.open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(names);writer.writerow(range(38))
    table=load_parameter_table(path)
    assert table.values.shape==(1,38)
    assert table.unresolved==('fmax_or_slope_col21',)
    assert not table.metadata['model_application_ready']
    path.write_text('a,b\n1,2\n')
    with pytest.raises(ValueError,match='38'):load_parameter_table(path)


def test_local_reference_data_readers_when_present():
    root=Path(__file__).parents[1]/'data/reference'
    if not (root/'Climate_Forcing/2003-01.nc').exists():pytest.skip('local-only site data absent')
    source=load_forcing([root/'Climate_Forcing/2003-01.nc'])
    assert len(source.time)==744
    site=load_site_static(root/'SurfaceData_1x1_Panama_input_ELMFATES.c210101.nc',root/'domain_1x1_Panama_ELM_c200422.nc')
    assert site.metadata['soil_layers']==10
    assert site.metadata['initial_state'] is False
    assert site.monthly_vegetation['MONTHLY_LAI'].shape==(12,17)
    assert site.metadata['units']['KSAT']=='unitless'
    assert site.soil_color==17 and site.soil_color_classes==20
    assert site.topography == pytest.approx(dict(TOPO=205.25748, SLOPE=.48404008,
        STD_ELEV=138.87323, FMAX=.44711204))
    assert site.metadata['units']['SLOPE']=='degrees'
    table=load_parameter_table(root/'Parameters_1000simulations_38parameter_values_corrected_header.csv')
    assert table.values.shape==(1000,38)
    assert len(table.unresolved)==2


def test_static_reader_layers_and_coordinate_guard(tmp_path):
    surface=tmp_path/'surface.nc';domain=tmp_path/'domain.nc'
    with netcdf.Dataset(surface,'w') as ds:
        ds.createDimension('gridcell',1);ds.createDimension('nlevsoi',10)
        ds.createDimension('time',12);ds.createDimension('lsmpft',2)
        for name,value in [('LATIXY',9.153),('LONGXY',-79.8461)]:
            ds.createVariable(name,'f8',('gridcell',))[:]=value
        for name in ('PCT_SAND','PCT_CLAY','ORGANIC','KSAT','BSW','WATSAT','SUCSAT'):
            v=ds.createVariable(name,'f8',('nlevsoi',));v[:]=np.arange(10)+1.;v.units='unitless'
        for name in ('MONTHLY_LAI','MONTHLY_SAI','MONTHLY_HEIGHT_TOP','MONTHLY_HEIGHT_BOT'):
            ds.createVariable(name,'f8',('time','lsmpft','gridcell'))[:]=1.
    with netcdf.Dataset(domain,'w') as ds:
        ds.createDimension('cell',1)
        for name,value in [('yc',9.153),('xc',280.1539),('frac',1.),('mask',1.),('area',.001)]:
            ds.createVariable(name,'f8',('cell',))[:]=value
    site=load_site_static(surface,domain)
    assert site.soil['KSAT'].shape==(10,)
    assert site.monthly_vegetation['MONTHLY_LAI'].shape==(12,2)
    assert site.soil_color is None and site.soil_color_classes is None
    with netcdf.Dataset(surface,'a') as ds:
        ds.createVariable('SOIL_COLOR','i4',('gridcell',))[:]=17
    with pytest.raises(ValueError,match='together'):load_site_static(surface,domain)
    with netcdf.Dataset(surface,'a') as ds:ds.createVariable('mxsoil_color','i4')[:]=20
    optical=load_site_static(surface,domain)
    assert optical.soil_color==17 and optical.soil_color_classes==20
    with netcdf.Dataset(surface,'a') as ds:ds['SOIL_COLOR'][:]=21
    with pytest.raises(ValueError,match='soil color'):load_site_static(surface,domain)
    with netcdf.Dataset(surface,'a') as ds:ds['SOIL_COLOR'][:]=17
    with netcdf.Dataset(domain,'a') as ds:ds['yc'][:]=0.
    with pytest.raises(ValueError,match='coordinates'):load_site_static(surface,domain)
